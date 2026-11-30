import assert from 'node:assert/strict';
import test from 'node:test';
import {createE4BV1TvmRunner} from '../src/strands/gemma4-v1-e4b-runtime.mjs';

type Input = Parameters<typeof createE4BV1TvmRunner>[0];
const input = {graph: new Uint8Array([0]), bindings: {}, sources: {}} as unknown as Input;

async function withGpu<T>(gpu: unknown, work: () => Promise<T>): Promise<T> {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {configurable: true, value: gpu === undefined ? undefined : {gpu}});
  try {
    return await work();
  } finally {
    if (previous) Object.defineProperty(globalThis, 'navigator', previous);
    else Reflect.deleteProperty(globalThis, 'navigator');
  }
}

test('E4B TVM runner fails clearly when WebGPU is unavailable', async () => {
  await withGpu(undefined, async () => {
    await assert.rejects(createE4BV1TvmRunner(input), {
      code: 'UNSUPPORTED_ENVIRONMENT',
      message: 'WebGPU is unavailable.'
    });
  });
});

test('E4B TVM runner preserves cancellation before touching WebGPU', async () => {
  const reason = new Error('caller cancelled');
  const controller = new AbortController();
  controller.abort(reason);
  let adapters = 0;
  await withGpu(
    {
      requestAdapter() {
        adapters++;
      }
    },
    async () => {
      await assert.rejects(createE4BV1TvmRunner({...input, signal: controller.signal}), (error) => error === reason);
    }
  );
  assert.equal(adapters, 0);
});

test('E4B TVM runner destroys its device if the graph cannot instantiate', async () => {
  let destroyed = 0;
  const device = {
    lost: new Promise(() => {}),
    destroy() {
      destroyed++;
    }
  };
  const limits = {
    maxBufferSize: 1024,
    maxStorageBufferBindingSize: 1024,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupStorageSize: 1024,
    maxComputeInvocationsPerWorkgroup: 128
  };
  const gpu = {
    async requestAdapter() {
      return {
        limits,
        async requestDevice() {
          return device;
        }
      };
    }
  };
  await withGpu(gpu, async () => {
    await assert.rejects(createE4BV1TvmRunner(input));
  });
  assert.equal(destroyed, 1);
});

test('E4B TVM runner preserves the graph error if device cleanup also fails', async () => {
  let destroyed = 0;
  const device = {
    lost: new Promise(() => {}),
    destroy() {
      destroyed++;
      throw new Error('cleanup failed');
    }
  };
  const limits = {
    maxBufferSize: 1024,
    maxStorageBufferBindingSize: 1024,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupStorageSize: 1024,
    maxComputeInvocationsPerWorkgroup: 128
  };
  const gpu = {
    async requestAdapter() {
      return {
        limits,
        async requestDevice() {
          return device;
        }
      };
    }
  };
  await withGpu(gpu, async () => {
    await assert.rejects(createE4BV1TvmRunner(input), WebAssembly.CompileError);
  });
  assert.equal(destroyed, 1);
});

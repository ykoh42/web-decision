import assert from 'node:assert/strict';
import test from 'node:test';
import {requestE4BV1Device, waitForE4BV1Runtime} from '../src/strands/gemma4-v1-e4b-startup.mjs';
import {createResettableE4BRunner} from '../src/strands/gemma4-v1-e4b-resettable.mjs';
import {createGemma4V1E4BSession} from '../src/strands/gemma4-v1-e4b-session.mjs';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return {promise, resolve};
}
const tick = () => new Promise<void>((resolve) => setImmediate(resolve));
const limits = {
  maxBufferSize: 1024,
  maxStorageBufferBindingSize: 1024,
  maxStorageBuffersPerShaderStage: 8,
  maxComputeWorkgroupStorageSize: 1024,
  maxComputeInvocationsPerWorkgroup: 128
};

test('aborting a pending adapter request never starts a device request', async () => {
  const pending = deferred<GPUAdapter>();
  const controller = new AbortController();
  const reason = new Error('cancelled adapter');
  let requested = 0;
  const gpu = {requestAdapter: () => pending.promise} as unknown as GPU;
  const task = requestE4BV1Device(gpu, controller.signal);
  controller.abort(reason);
  await assert.rejects(task, (error) => error === reason);
  pending.resolve({
    requestDevice() {
      requested++;
    }
  } as unknown as GPUAdapter);
  await tick();
  assert.equal(requested, 0);
});

test('a GPU device arriving after cancellation is destroyed once', async () => {
  const pending = deferred<GPUDevice>();
  const started = deferred<void>();
  const controller = new AbortController();
  const reason = new Error('cancelled device');
  let destroyed = 0;
  const gpu = {
    async requestAdapter() {
      return {
        limits,
        requestDevice() {
          started.resolve();
          return pending.promise;
        }
      };
    }
  } as unknown as GPU;
  const task = requestE4BV1Device(gpu, controller.signal);
  await started.promise;
  controller.abort(reason);
  await assert.rejects(task, (error) => error === reason);
  pending.resolve({
    destroy() {
      destroyed++;
    }
  } as GPUDevice);
  await tick();
  assert.equal(destroyed, 1);
});

test('a TVM instance arriving after cancellation is disposed once', async () => {
  const pending = deferred<{dispose(): void}>();
  const controller = new AbortController();
  const reason = new Error('cancelled runtime');
  let disposed = 0;
  const task = waitForE4BV1Runtime(() => pending.promise, controller.signal);
  controller.abort(reason);
  await assert.rejects(task, (error) => error === reason);
  pending.resolve({
    dispose() {
      disposed++;
    }
  });
  await tick();
  assert.equal(disposed, 1);
});

test('dispose interrupts recreation and closes a runtime returned afterwards', async () => {
  let lateDisposed = 0;
  const started = deferred<void>();
  const late = deferred<{
    supportsPrefixReuse: boolean;
    run(): Promise<never[]>;
    releaseCachedMemory(): void;
    dispose(): void;
  }>();
  const first = {
    supportsPrefixReuse: true,
    async run() {
      return [];
    },
    releaseCachedMemory() {},
    dispose() {}
  };
  const runner = createResettableE4BRunner(first, (signal) => {
    started.resolve();
    return waitForE4BV1Runtime(() => late.promise, signal);
  });
  const tokenizer = {
    encode: (text: string) => ({ids: Array.from(text, (character) => character.codePointAt(0)!)}),
    decode: (ids: number[]) => String.fromCodePoint(...ids)
  };
  const session = createGemma4V1E4BSession(tokenizer, runner);
  await session.releaseCachedMemory();
  const task = session.systemOne({state: 'test', questions: {q: {instructions: 'confirm'}}});
  await started.promise;
  const dispose = session.dispose();
  await assert.rejects(task, {code: 'SESSION_CLOSED'});
  await dispose;
  late.resolve({
    supportsPrefixReuse: true,
    async run() {
      return [];
    },
    releaseCachedMemory() {},
    dispose() {
      lateDisposed++;
    }
  });
  await tick();
  assert.equal(lateDisposed, 1);
});

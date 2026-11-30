import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {withE4BStage} from '../src/strands/gemma4-v1-e4b-stage.mjs';
import type {DLDevice, Instance, Tensor, VirtualMachine} from '../src/runtime/tvm-types.js';

const digest = (value: Uint8Array) => createHash('sha256').update(value).digest('hex');

function fixture() {
  const weight = new Float32Array([1, 2]);
  const binding = {
    argument: 'p_weight',
    source: 'head',
    tensor: 'weight',
    source_shape: [2],
    source_dtype: 'torch.float32',
    graph_shape: [2],
    graph_dtype: 'float32',
    sha256: digest(new Uint8Array(weight.buffer))
  };
  const irSha = 'b'.repeat(64);
  const description = new TextEncoder().encode(JSON.stringify({project: [binding], project_ir_sha256: irSha}));
  const unavailable = {
    async readGraphTensor(): Promise<never> {
      throw new Error('Unexpected source');
    }
  };
  const head = {
    async readGraphTensor() {
      return weight;
    }
  };
  const events: string[] = [];
  const result = {tag: 'real-result-placeholder'};
  const runtime = {
    beginScope() {
      events.push('begin');
    },
    endScope() {
      events.push('end');
    },
    empty(shape: number[], dtype: string) {
      events.push(`empty:${shape.join(',')}:${dtype}`);
      return {
        copyFrom(data: Float32Array) {
          assert.equal(data, weight);
          events.push('copy');
          return this;
        }
      };
    }
  } as unknown as Instance;
  const device = {
    async sync() {
      events.push('sync');
    }
  } as DLDevice;
  const input = {tag: 'input'} as unknown as Tensor;
  const vm = {
    getFunction(name: string) {
      assert.equal(name, 'main');
      return (...args: unknown[]) => {
        assert.equal(args[0], input);
        assert.equal(args.length, 2);
        events.push('invoke');
        return result;
      };
    }
  } as VirtualMachine;
  return {
    events,
    result,
    options: {
      runtime,
      device,
      vm,
      entry: 'main',
      inputs: [input],
      description,
      descriptionSha: digest(description),
      stage: 'project' as const,
      irSha,
      sources: {base: unavailable, adapter: unavailable, head},
      async useResult(value: unknown) {
        assert.equal(value, result);
        events.push('use');
        return 'done';
      }
    }
  };
}

test('stage supplies verified weights in order and keeps result use within scope', async () => {
  const {events, options} = fixture();
  assert.equal(await withE4BStage(options), 'done');
  assert.deepEqual(events, ['begin', 'empty:2:float32', 'copy', 'invoke', 'sync', 'use', 'end']);
});

test('stage preserves GPU failure when scope cleanup also fails', async () => {
  const {events, options} = fixture();
  const gpuError = new Error('device lost');
  options.device.sync = async () => {
    throw gpuError;
  };
  options.runtime.endScope = () => {
    events.push('end');
    throw new Error('cleanup');
  };
  await assert.rejects(withE4BStage(options), (error) => error === gpuError);
  assert.deepEqual(events, ['begin', 'empty:2:float32', 'copy', 'invoke', 'end']);
});

test('failed provenance or earlier cancellation does not enter a GPU scope', async () => {
  const {events, options} = fixture();
  await assert.rejects(withE4BStage({...options, irSha: '0'.repeat(64)}), {code: 'INVALID_ASSET'});
  const controller = new AbortController();
  const reason = new Error('cancelled');
  controller.abort(reason);
  await assert.rejects(withE4BStage({...options, signal: controller.signal}), (error) => error === reason);
  assert.deepEqual(events, []);
});

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {runE4BV1Layer} from '../src/strands/gemma4-v1-e4b-layer.mjs';
import type {DLDevice, Instance, Tensor, VirtualMachine} from '../src/runtime/tvm-types.js';

const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
class FakeTensor {
  disposed = 0;
  data?: Int32Array;
  constructor(
    readonly shape: number[],
    readonly dtype = 'float32'
  ) {}
  copyFrom(data: Int32Array) {
    if (data instanceof Int32Array) this.data = data;
    return this;
  }
  dispose() {
    this.disposed++;
  }
}

type CreateTensor = (shape: number[]) => FakeTensor;
function project(name: string, index: number, length: number, create: CreateTensor) {
  const width = name === 'project5_main' || name === 'project29_main' ? 512 : 256;
  const query = create([1, 8, length, width]);
  if (index >= 24) return query;
  const key = create([1, 2, length, width]),
    value = create([1, 2, length, width]);
  return {
    get(i: number) {
      return [query, key, value][i];
    }
  };
}

function execute(name: string, args: unknown[], create: CreateTensor, offsets: number[], positions: number[]) {
  if (name.startsWith('query_slice')) {
    const offset = (args[1] as FakeTensor).data![0]!,
      template = args[2] as FakeTensor;
    offsets.push(offset);
    return create([1, 8, template.shape[1]!, name.includes('full') ? 512 : 256]);
  }
  if (name === 'hidden_slice_main' || name === 'per_slice_main')
    return create([1, (args[2] as FakeTensor).shape[1]!, name === 'hidden_slice_main' ? 2560 : 256]);
  if (name.startsWith('attention_')) {
    positions.push((args[4] as FakeTensor).data![0]!);
    return create([1, (args[0] as FakeTensor).shape[2]!, 8, name.includes('full') ? 512 : 256]);
  }
  if (name.startsWith('tail')) return create([1, (args[0] as FakeTensor).shape[1]!, 2560]);
  if (name.startsWith('kv_concat'))
    return create([
      1,
      2,
      (args[0] as FakeTensor).shape[2]! + (args[1] as FakeTensor).shape[2]!,
      name.includes('full') ? 512 : 256
    ]);
  if (name === 'concat_main')
    return create([1, (args[0] as FakeTensor).shape[1]! + (args[1] as FakeTensor).shape[1]!, 2560]);
  throw new Error(`Unexpected entry: ${name}`);
}

test('prefix capture and suffix execution preserve all KV positions without taking borrowed tensors', async () => {
  const prefixRun = fixture(5);
  const prefix = await runE4BV1Layer(prefixRun.deps, {...prefixRun.input, captureKeyValues: true});
  assert.ok(prefix.shared);
  const suffixRun = fixture(3);
  const suffix = await runE4BV1Layer(suffixRun.deps, {...suffixRun.input, prefix: prefix.shared});
  assert.deepEqual(suffixRun.positions, [5]);
  assert.deepEqual(suffix.hidden.shape, [1, 3, 2560]);
  assert.equal((prefix.shared.key as unknown as FakeTensor).disposed, 0);
  assert.equal((prefix.shared.value as unknown as FakeTensor).disposed, 0);
  suffix.hidden.dispose();
  prefix.hidden.dispose();
  prefix.shared.key.dispose();
  prefix.shared.value.dispose();
});

function fixture(length: number, index = 0) {
  const scopes: FakeTensor[][] = [];
  const made: FakeTensor[] = [];
  const offsets: number[] = [];
  const positions: number[] = [];
  const create = (shape: number[], dtype = 'float32') => {
    const tensor = new FakeTensor(shape, dtype);
    made.push(tensor);
    scopes.at(-1)!.push(tensor);
    return tensor;
  };
  const runtime = {
    beginScope() {
      scopes.push([]);
    },
    endScope() {
      for (const tensor of scopes.pop()!) tensor.dispose();
    },
    detachFromCurrentScope(value: FakeTensor) {
      const scope = scopes.at(-1)!,
        at = scope.indexOf(value);
      assert.notEqual(at, -1);
      scope.splice(at, 1);
      return value;
    },
    empty(shape: number[], dtype: string) {
      return create(shape, dtype);
    }
  } as unknown as Instance & {detachFromCurrentScope<T extends Tensor & {dispose(): void}>(value: T): T};
  const device = {async sync() {}} as DLDevice;
  const vm = {
    getFunction(name: string) {
      return (...args: unknown[]) => {
        if (name.startsWith('project')) return project(name, index, length, create);
        return execute(name, args, create, offsets, positions);
      };
    }
  } as VirtualMachine;
  const hidden = new FakeTensor([1, length, 2560]);
  const perLayer = new FakeTensor([1, length, 256]);
  const cosine = new FakeTensor([1, length, 256]),
    sine = new FakeTensor([1, length, 256]);
  const array = new Float32Array([1]);
  const binding = {
    argument: 'weight',
    source: 'head',
    tensor: 'weight',
    source_shape: [1],
    source_dtype: 'torch.float32',
    graph_shape: [1],
    graph_dtype: 'float32',
    sha256: sha(new Uint8Array(array.buffer))
  };
  const ir = 'b'.repeat(64);
  const bytes = new TextEncoder().encode(
    JSON.stringify({layer: index, project: [binding], tail: [binding], project_ir_sha256: ir, tail_ir_sha256: ir})
  );
  const source = {
    async readGraphTensor() {
      return array;
    }
  };
  const deps = {runtime, device, vm, sources: {base: source, adapter: source, head: source}};
  const manifest = {bytes, sha256: sha(bytes), irSha256: ir};
  const input = {
    index,
    hidden: hidden as unknown as Tensor & {dispose(): void},
    perLayer: perLayer as unknown as Tensor,
    cosine: cosine as unknown as Tensor,
    sine: sine as unknown as Tensor,
    retainShared: index === 22 || index === 23,
    project: manifest,
    tail: manifest
  };
  return {deps, input, made, offsets, positions, scopes, hidden, perLayer};
}

test('real layer orchestration executes all query tiles and releases intermediate GPU handles', async () => {
  const {deps, input, made, offsets, positions, scopes, hidden, perLayer} = fixture(129);
  const result = await runE4BV1Layer(deps, input);
  assert.deepEqual(offsets, [0, 64, 128]);
  assert.deepEqual(positions, [0, 64, 128]);
  assert.deepEqual(result.hidden.shape, [1, 129, 2560]);
  assert.equal(result.shared, undefined);
  assert.equal(scopes.length, 0);
  assert.equal(hidden.disposed, 0);
  assert.equal(perLayer.disposed, 0);
  assert.ok(made.filter((value) => !Object.is(value, result.hidden)).every((value) => value.disposed === 1));
  result.hidden.dispose();
});

test('layer cleans all detached tiles when device synchronization fails', async () => {
  const {deps, input, made, scopes, hidden} = fixture(129);
  const reason = new Error('device lost');
  let calls = 0;
  deps.device.sync = async () => {
    if (++calls === 2) throw reason;
  };
  await assert.rejects(runE4BV1Layer(deps, input), (error) => error === reason);
  assert.equal(scopes.length, 0);
  assert.equal(hidden.disposed, 0);
  assert.ok(made.every((value) => value.disposed === 1));
});

test('producer returns its KV but a mismatched layer manifest is refused', async () => {
  const {deps, input, made} = fixture(3, 22);
  const result = await runE4BV1Layer(deps, input);
  assert.ok(result.shared);
  assert.equal(result.shared.key.shape[2], 3);
  assert.ok(
    made
      .filter(
        (value) =>
          !Object.is(value, result.hidden) &&
          !Object.is(value, result.shared!.key) &&
          !Object.is(value, result.shared!.value)
      )
      .every((value) => value.disposed === 1)
  );
  result.hidden.dispose();
  result.shared.key.dispose();
  result.shared.value.dispose();
  await assert.rejects(runE4BV1Layer(deps, {...input, index: 21, retainShared: false}), {code: 'INVALID_ASSET'});
});

test('a shared-KV layer borrows the full cache without disposing it', async () => {
  const {deps, input, made, offsets, positions} = fixture(65, 24);
  const key = new FakeTensor([1, 2, 67, 256]),
    value = new FakeTensor([1, 2, 67, 256]);
  const shared = {
    key: key as unknown as Tensor & {dispose(): void},
    value: value as unknown as Tensor & {dispose(): void}
  };
  const result = await runE4BV1Layer(deps, {...input, shared});
  assert.deepEqual(offsets, [0, 64]);
  assert.deepEqual(positions, [2, 66]);
  assert.deepEqual(result.hidden.shape, [1, 65, 2560]);
  assert.equal(key.disposed, 0);
  assert.equal(value.disposed, 0);
  assert.ok(made.filter((item) => !Object.is(item, result.hidden)).every((item) => item.disposed === 1));
  result.hidden.dispose();
});

test('user cancellation after a tile sync releases all intermediate handles', async () => {
  const {deps, input, made, scopes} = fixture(129);
  const controller = new AbortController(),
    reason = new Error('user cancelled');
  deps.device.sync = async () => {
    controller.abort(reason);
  };
  await assert.rejects(runE4BV1Layer(deps, {...input, signal: controller.signal}), (error) => error === reason);
  assert.equal(scopes.length, 0);
  assert.ok(made.every((item) => item.disposed === 1));
});

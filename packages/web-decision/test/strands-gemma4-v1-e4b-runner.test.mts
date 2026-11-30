import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {createE4BV1OwnedRunner} from '../src/strands/gemma4-v1-e4b-runner.mjs';

const hash = (value: Uint8Array) => createHash('sha256').update(value).digest('hex');
class Tensor {
  disposed = 0;
  data: ArrayBufferView | undefined;
  constructor(
    readonly shape: number[],
    readonly dtype = 'float32'
  ) {}
  copyFrom(value: ArrayBufferView | Tensor) {
    this.data = value instanceof Tensor ? value.data : value;
    return this;
  }
  dispose() {
    this.disposed++;
  }
  toArray() {
    if (this.data instanceof Float32Array) return this.data;
    return new Float32Array(this.shape.reduce((a, b) => a * b, 1));
  }
}
type Make = (shape: number[], dtype?: string) => Tensor;
function project(name: string, args: Tensor[], make: Make) {
  const n = args[0]!.shape[1]!,
    width = name.includes('5_') || name.includes('29_') ? 512 : 256,
    q = make([1, 8, n, width]);
  if (name.includes('24_') || name.includes('29_')) return q;
  const k = make([1, 2, n, width]),
    v = make([1, 2, n, width]);
  return {
    get(i: number) {
      return [q, k, v][i];
    }
  };
}
function rotary(name: string, args: Tensor[], make: Make, positions: number[][]) {
  positions.push(Array.from(args[0]!.data as Int32Array));
  const n = args[0]!.shape[1]!,
    width = name.includes('full') ? 512 : 256;
  return {
    get() {
      return make([1, n, width]);
    }
  };
}
function setup(outerFailure?: Error, headLogits?: Float32Array) {
  const scopes: Tensor[][] = [],
    positions: number[][] = [],
    rows: string[] = [],
    entries: string[] = [],
    made: Tensor[] = [];
  const make = (shape: number[], dtype = 'float32') => {
    const value = new Tensor(shape, dtype);
    made.push(value);
    scopes.at(-1)!.push(value);
    return value;
  };
  const runtime = {
    beginScope() {
      scopes.push([]);
    },
    endScope() {
      for (const value of scopes.pop()!) if (!value.disposed) value.dispose();
      if (outerFailure && scopes.length === 0) throw outerFailure;
    },
    detachFromCurrentScope(value: Tensor) {
      const scope = scopes.at(-1)!,
        i = scope.indexOf(value);
      assert.notEqual(i, -1);
      scope.splice(i, 1);
      return value;
    },
    empty(shape: number[], dtype: string) {
      return make(shape, dtype);
    },
    cpu() {
      return device;
    }
  };
  const device = {async sync() {}};
  const vm = {
    getFunction(name: string) {
      return (...args: Tensor[]) => {
        entries.push(name);
        if (name === 'word_main' || name === 'norm_main') return make(args[0]!.shape);
        if (name.startsWith('rotary')) return rotary(name, args, make, positions);
        if (name === 'per_layer_main') return make([1, args[0]!.shape[1]!, 256]);
        if (name.startsWith('project')) return project(name, args, make);
        if (name.startsWith('kv_concat'))
          return make([1, 2, args[0]!.shape[2]! + args[1]!.shape[2]!, args[0]!.shape[3]!]);
        if (name.startsWith('query_slice')) return make([1, 8, args[2]!.shape[1]!, args[0]!.shape[3]!]);
        if (name === 'hidden_slice_main' || name === 'per_slice_main')
          return make([1, args[2]!.shape[1]!, name === 'hidden_slice_main' ? 2560 : 256]);
        if (name.startsWith('attention')) return make([1, args[0]!.shape[2]!, 8, args[0]!.shape[3]!]);
        if (name.startsWith('tail')) return make([1, args[0]!.shape[1]!, 2560]);
        if (name === 'concat_main') return make([1, args[0]!.shape[1]! + args[1]!.shape[1]!, 2560]);
        if (name === 'head_main') {
          const result = make([1, args[1]!.shape[1]!]);
          result.data = headLogits;
          return result;
        }
        throw Error(`Unexpected graph function ${name}`);
      };
    }
  };
  const data = new Float32Array([1]),
    binding = {
      argument: 'weight',
      source: 'base',
      tensor: 'weight',
      source_shape: [1],
      source_dtype: 'torch.float32',
      graph_shape: [1],
      graph_dtype: 'float32',
      sha256: hash(new Uint8Array(data.buffer))
    };
  const ir = 'b'.repeat(64);
  const manifest = (layer: number, stage: string) => {
    const bytes = new TextEncoder().encode(JSON.stringify({layer, [stage]: [binding], [`${stage}_ir_sha256`]: ir}));
    return {bytes, sha256: hash(bytes), irSha256: ir};
  };
  const base = {
    async readGraphTensor() {
      return data;
    },
    async readEmbeddingRows(ids: readonly number[], layer?: number) {
      rows.push(`${ids.join(',')}:${layer === undefined ? 'word' : layer}`);
      return new Float32Array(ids.length * (layer === undefined ? 2560 : 256));
    }
  };
  const deps = {
    runtime,
    device,
    vm,
    sources: {base, adapter: base, head: base},
    layers: Array.from({length: 42}, (_, i) => ({
      project: manifest(i, 'project'),
      tail: manifest(i, 'tail'),
      perLayer: manifest(i, 'per_layer')
    })),
    norm: manifest(0, 'norm'),
    head: manifest(0, 'head'),
    releaseCachedMemory() {},
    dispose() {}
  };
  return {deps, positions, rows, entries, scopes, made};
}

test('runner preserves negative-infinite logits but rejects NaN and positive infinity', async () => {
  for (const invalid of [-Infinity, Infinity, NaN]) {
    const {deps} = setup(undefined, new Float32Array([0, invalid]));
    const runner = createE4BV1OwnedRunner(deps as never);
    const work = () =>
      runner.run([11], [{ids: [21, 22], answerIndex: 1, optionIndices: [0, 1]}], new AbortController().signal);
    if (invalid === -Infinity) assert.deepEqual(await work(), [new Float32Array([0, -Infinity])]);
    else await assert.rejects(work(), /Invalid E4B pointer output/);
  }
});

test('a failed outer prefix scope disposes all captured KV tensors and preserves the failure', async () => {
  const failure = new Error('device lost during scope cleanup');
  const {deps, made} = setup(failure);
  const runner = createE4BV1OwnedRunner(deps as never);
  await assert.rejects(
    runner.run(
      [11, 12],
      [
        {ids: [21, 22], answerIndex: 1, optionIndices: [0, 1]},
        {ids: [31, 32], answerIndex: 1, optionIndices: [0, 1]}
      ],
      new AbortController().signal,
      true
    ),
    (error) => error === failure
  );
  assert.ok(made.every((tensor) => tensor.disposed === 1));
});

test('runner precomputes shared prefix once and executes two complete suffix decoders', async () => {
  const {deps, positions, rows, entries, scopes} = setup();
  const runner = createE4BV1OwnedRunner(deps as never);
  const result = await runner.run(
    [11, 12],
    [
      {ids: [21, 22], answerIndex: 1, optionIndices: [0, 1]},
      {ids: [31, 32, 33], answerIndex: 2, optionIndices: [0, 1]}
    ],
    new AbortController().signal,
    true
  );
  assert.equal(runner.supportsPrefixReuse, true);
  assert.deepEqual(
    result.map((item) => item.length),
    [2, 2]
  );
  assert.equal(entries.filter((name) => name.startsWith('project')).length, 24 + 42 * 2);
  assert.equal(entries.filter((name) => name.startsWith('kv_concat')).length, 24 * 2 * 2);
  assert.deepEqual(positions, [
    [0, 1],
    [0, 1],
    [2, 3],
    [2, 3],
    [2, 3, 4],
    [2, 3, 4]
  ]);
  assert.equal(rows.filter((value) => value === '11,12:word').length, 1);
  assert.equal(scopes.length, 0);
});

test('runner keeps separate complete requests when prefix reuse is disabled', async () => {
  const {deps, rows, entries} = setup();
  const runner = createE4BV1OwnedRunner(deps as never);
  await runner.run(
    [11, 12],
    [
      {ids: [21, 22], answerIndex: 1, optionIndices: [0, 1]},
      {ids: [31, 32], answerIndex: 1, optionIndices: [0, 1]}
    ],
    new AbortController().signal,
    false
  );
  assert.equal(entries.filter((name) => name.startsWith('project')).length, 84);
  assert.equal(entries.filter((name) => name.startsWith('kv_concat')).length, 0);
  assert.ok(rows.includes('11,12,21,22:word'));
  assert.ok(rows.includes('11,12,31,32:word'));
});

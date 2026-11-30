import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {open, readFile} from 'node:fs/promises';
import test from 'node:test';
import {
  loadE4BGraphWeights,
  loadE4BStageWeights,
  type E4BGraphBinding
} from '../src/strands/gemma4-v1-e4b-bindings.mjs';
import {e4bV1SourceIdentity, openE4BRangeSource} from '../src/strands/gemma4-v1-e4b-source.mjs';
import type {AssetCache} from '../src/assets.js';

const digest = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const base = new URL('https://example.invalid/model/');

test(
  'real E4B base inventory verifies first and last embedding rows and offline reuse',
  {skip: !process.env.E4B_BASE_INVENTORY || !process.env.E4B_BASE_FILE},
  async () => {
    const raw = await readFile(process.env.E4B_BASE_INVENTORY!);
    assert.equal(digest(raw), '93de4a6c10d7ed50b51da6a8c89a4def3b551dca5e1afd68b0842de0f0112b7a');
    const inventory = JSON.parse(raw.toString());
    const file = await open(process.env.E4B_BASE_FILE!, 'r');
    const size = (await file.stat()).size;
    const original = globalThis.fetch;
    const saved = cache();
    let requests = 0;
    globalThis.fetch = async (_input, init) => {
      requests++;
      const match = /^bytes=(\d+)-(\d+)$/u.exec(new Headers(init?.headers).get('range') ?? '');
      if (!match) throw new Error('Missing range');
      const start = Number(match[1]),
        end = Number(match[2]),
        bytes = new Uint8Array(end - start + 1);
      assert.equal((await file.read(bytes, 0, bytes.length, start)).bytesRead, bytes.length);
      return new Response(bytes, {status: 206, headers: {'content-range': `bytes ${start}-${end}/${size}`}});
    };
    try {
      const source = await openE4BRangeSource(raw, digest(raw), e4bV1SourceIdentity('base'), base, {cache: saved});
      const ids = [0, 1, 262143, 0];
      for (const layer of [undefined, 0, 41]) {
        const width = layer === undefined ? 2560 : 256;
        const tensor =
          inventory.tensors[
            `model.language_model.${layer === undefined ? 'embed_tokens' : 'embed_tokens_per_layer'}.weight`
          ];
        const result = await source.readEmbeddingRows(ids, layer);
        for (const [index, id] of ids.entries()) {
          const position = tensor.offset + id * tensor.shape[1] * 2 + (layer ?? 0) * width * 2;
          const bytes = new Uint8Array(width * 2);
          assert.equal((await file.read(bytes, 0, bytes.length, position)).bytesRead, bytes.length);
          const view = new DataView(bytes.buffer),
            bits = new Uint32Array(result.buffer);
          for (let column = 0; column < width; column++)
            assert.equal(bits[index * width + column], (view.getUint16(column * 2, true) << 16) >>> 0);
        }
      }
      source.dispose();
      const count = requests;
      const offline = await openE4BRangeSource(raw, digest(raw), e4bV1SourceIdentity('base'), base, {
        cache: saved,
        offline: true
      });
      assert.equal((await offline.readEmbeddingRows(ids, 41)).length, ids.length * 256);
      assert.equal(requests, count);
      offline.dispose();
    } finally {
      globalThis.fetch = original;
      await file.close();
    }
  }
);

test(
  'real E4B layer-zero TVM LoRA bindings match original range-loaded tensor bytes',
  {skip: !process.env.E4B_ADAPTER_INVENTORY || !process.env.E4B_ADAPTER_FILE || !process.env.E4B_LAYER0_BINDINGS},
  async () => {
    const raw = await readFile(process.env.E4B_ADAPTER_INVENTORY!);
    const spec = JSON.parse(await readFile(process.env.E4B_LAYER0_BINDINGS!, 'utf8'));
    const bindings = (spec.project as E4BGraphBinding[]).filter((entry) => entry.source === 'adapter').slice(0, 2);
    assert.equal(bindings.length, 2);
    const file = await open(process.env.E4B_ADAPTER_FILE!, 'r');
    const size = (await file.stat()).size;
    const original = globalThis.fetch;
    globalThis.fetch = async (_url, init) => {
      const match = /^bytes=(\d+)-(\d+)$/u.exec(new Headers(init?.headers).get('range') ?? '');
      if (!match) throw new Error('Missing range');
      const start = Number(match[1]),
        end = Number(match[2]);
      const part = new Uint8Array(end - start + 1);
      const {bytesRead} = await file.read(part, 0, part.length, start);
      assert.equal(bytesRead, part.length);
      return new Response(part, {status: 206, headers: {'content-range': `bytes ${start}-${end}/${size}`}});
    };
    try {
      const adapter = await openE4BRangeSource(
        raw,
        '60e421099cca258e7797d71adbe8d92540a391ff728f4126063c84b4e4277f5b',
        e4bV1SourceIdentity('adapter'),
        base
      );
      const unavailable = {
        async readGraphTensor(): Promise<never> {
          throw new Error('Unexpected source');
        }
      };
      const weights = await loadE4BGraphWeights(bindings, {adapter, base: unavailable, head: unavailable});
      assert.equal(weights.length, 2);
      assert.ok(weights.every((value) => value instanceof Float32Array));
      if (typeof spec.project_ir_sha256 === 'string') {
        // The reduced two-parameter manifest is test-only; the full graph needs all parameters.
        const manifest = new TextEncoder().encode(
          JSON.stringify({project: bindings, project_ir_sha256: spec.project_ir_sha256})
        );
        const stage = await loadE4BStageWeights(manifest, digest(manifest), 'project', spec.project_ir_sha256, {
          adapter,
          base: unavailable,
          head: unavailable
        });
        assert.equal(stage.length, 2);
        await assert.rejects(
          loadE4BStageWeights(manifest, digest(manifest), 'project', '0'.repeat(64), {
            adapter,
            base: unavailable,
            head: unavailable
          }),
          {code: 'INVALID_ASSET'}
        );
      }
      const altered = [{...bindings[0]!, sha256: '0'.repeat(64)}];
      await assert.rejects(loadE4BGraphWeights(altered, {adapter, base: unavailable, head: unavailable}), {
        code: 'INVALID_ASSET'
      });
      await assert.rejects(
        loadE4BGraphWeights([bindings[0]!, bindings[0]!], {adapter, base: unavailable, head: unavailable}),
        {code: 'INVALID_ASSET'}
      );
      adapter.dispose();
    } finally {
      globalThis.fetch = original;
      await file.close();
    }
  }
);

function sample() {
  const header = new TextEncoder().encode(
    JSON.stringify({
      first: {dtype: 'F32', shape: [2], data_offsets: [0, 8]},
      second: {dtype: 'F32', shape: [1], data_offsets: [8, 12]}
    })
  );
  const file = new Uint8Array(8 + header.length + 12);
  new DataView(file.buffer).setBigUint64(0, BigInt(header.length), true);
  file.set(header, 8);
  file.set(
    Uint8Array.from({length: 12}, (_, i) => i),
    8 + header.length
  );
  const identity = {
    repository: 'test/model',
    revision: 'test',
    file: 'weights.safetensors',
    bytes: file.length,
    sha256: digest(file),
    dtype: 'F32'
  };
  const chunks: [number, number, string][] = [];
  for (let start = 0; start < file.length; start += 64) {
    const part = file.subarray(start, Math.min(start + 64, file.length));
    chunks.push([start, part.length, digest(part)]);
  }
  const inventory = {
    format: 'web-decision-strands-gemma4-v1-e4b-source-v1',
    ...identity,
    headerBytes: 8 + header.length,
    chunks,
    tensors: {
      first: {offset: 8 + header.length, length: 8, shape: [2], dtype: 'F32'},
      second: {offset: 16 + header.length, length: 4, shape: [1], dtype: 'F32'}
    }
  };
  return {file, identity, inventory};
}

function cache() {
  const values = new Map<string, Response>();
  return {
    async match(key: string) {
      return values.get(key)?.clone();
    },
    async put(key: string, value: Response) {
      values.set(key, value.clone());
    }
  } as unknown as AssetCache;
}

test('offline preparation survives restart, detects corruption and repairs only the bad range', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const values = new Map<string, Response>();
  const storage = {
    async match(key: string) {
      return values.get(key)?.clone();
    },
    async put(key: string, value: Response) {
      values.set(key, value.clone());
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  const online = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: storage});
  try {
    assert.equal(await online.hasCompleteOfflineWeights(), false);
    const progress: number[] = [];
    await online.prepareWeightsOffline({
      onProgress: (bytes, total) => {
        assert.equal(total, file.length);
        progress.push(bytes);
      }
    });
    assert.equal(progress.at(-1), file.length);
    assert.equal(await online.hasCompleteOfflineWeights(), true);
    assert.equal(await online.verifyOfflineWeights(), true);
    const before = network.count();
    const offline = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: storage, offline: true});
    assert.equal(await offline.verifyOfflineWeights(), true);
    assert.deepEqual(await offline.readTensor('second'), Uint8Array.from([8, 9, 10, 11]));
    assert.equal(network.count(), before);
    offline.dispose();

    const lastHash = inventory.chunks.at(-1)![2];
    const damaged = [...values.keys()].find((key) => key.includes(lastHash));
    assert.ok(damaged);
    const intact = [...values.keys()].filter((key) => key.includes('/sha256/') && key !== damaged);
    const previous = new Uint8Array(await values.get(damaged)!.arrayBuffer());
    previous[0] = previous[0]! ^ 1;
    values.set(damaged, new Response(previous));
    assert.equal(await online.hasCompleteOfflineWeights(), true); // Presence check does not rehash.
    assert.equal(await online.verifyOfflineWeights(), false);
    const activeFetch = globalThis.fetch;
    globalThis.fetch = async () => {
      throw new Error('network unavailable');
    };
    await assert.rejects(online.prepareWeightsOffline(), {code: 'ASSET_LOAD_FAILED'});
    assert.ok(intact.every((key) => values.has(key)));
    globalThis.fetch = activeFetch;
    await online.prepareWeightsOffline();
    assert.equal(await online.verifyOfflineWeights(), true);
  } finally {
    online.dispose();
    network.restore();
  }
});

test('offline preparation propagates cancellation and never commits when cache writes fail', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const unavailable = {
    async match() {
      return undefined;
    },
    async put() {
      throw new Error('storage quota exceeded');
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  const source = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: unavailable});
  try {
    const controller = new AbortController(),
      reason = new Error('cancelled');
    controller.abort(reason);
    await assert.rejects(source.prepareWeightsOffline({signal: controller.signal}), (error) => error === reason);
    await assert.rejects(source.prepareWeightsOffline(), {code: 'ASSET_LOAD_FAILED'});
    assert.equal(await source.hasCompleteOfflineWeights(), false);
  } finally {
    source.dispose();
    network.restore();
  }
});

function installFetch(file: Uint8Array) {
  const original = globalThis.fetch;
  let requests = 0;
  globalThis.fetch = async (_input, init) => {
    requests++;
    const range = new Headers(init?.headers).get('range');
    const match = /^bytes=(\d+)-(\d+)$/u.exec(range ?? '');
    if (!match) throw new Error('Missing range');
    const start = Number(match[1]);
    const end = Number(match[2]);
    return new Response(file.slice(start, end + 1), {
      status: 206,
      headers: {'content-range': `bytes ${start}-${end}/${file.length}`}
    });
  };
  return {
    restore() {
      globalThis.fetch = original;
    },
    count() {
      return requests;
    }
  };
}

test('verified source loads full tensors and ranges; offline reuses the same cache', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const saved = cache();
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: saved});
    assert.deepEqual(await source.readTensor('first'), Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7]));
    assert.deepEqual(await source.readTensorRange('first', 2, 3), Uint8Array.from([2, 3, 4]));
    const values = await source.readGraphTensor('first', [2], 'F32');
    assert.ok(values instanceof Float32Array);
    assert.deepEqual([...new Uint32Array(values.buffer)], [0x03020100, 0x07060504]);
    const sliced = await source.readGraphTensorSlice('first', 4, 4, [1], 'F32');
    assert.deepEqual([...new Uint32Array(sliced.buffer)], [0x07060504]);
    const slicedBinding: E4BGraphBinding = {
      argument: 'slice',
      source: 'head',
      tensor: 'first',
      source_shape: [1],
      source_dtype: 'torch.float32',
      source_slice: {offset: 4, length: 4},
      graph_shape: [1],
      graph_dtype: 'float32',
      sha256: digest(new Uint8Array(sliced.buffer))
    };
    const sliceWeights = await loadE4BGraphWeights([slicedBinding], {base: source, adapter: source, head: source});
    assert.deepEqual([...new Uint32Array(sliceWeights[0]!.buffer)], [0x07060504]);
    await assert.rejects(source.readGraphTensorSlice('first', 2, 4, [1], 'F32'), {code: 'INVALID_ASSET'});
    await assert.rejects(source.readGraphTensorSlice('first', 4, 8, [2], 'F32'), {code: 'INVALID_ASSET'});
    await assert.rejects(source.readGraphTensorSlice('first', 4, 4, [2], 'F32'), {code: 'INVALID_ASSET'});
    await assert.rejects(source.readGraphTensor('first', [1], 'F32'), {code: 'INVALID_ASSET'});
    await assert.rejects(source.readGraphTensor('first', [2], 'BF16'), {code: 'INVALID_ASSET'});
    await assert.rejects(source.readTensorRange('first', 7, 2), {code: 'INVALID_ASSET'});
    const before = network.count();
    source.dispose();
    await assert.rejects(source.readTensor('first'), {code: 'SESSION_CLOSED'});
    const offline = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: saved, offline: true});
    assert.deepEqual(await offline.readTensor('first'), Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7]));
    assert.equal(network.count(), before);
    offline.dispose();
  } finally {
    network.restore();
  }
});

test('rejects changed inventory, identity, malformed metadata, and corrupted remote bytes', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  await assert.rejects(openE4BRangeSource(raw, '0'.repeat(64), identity, base), {code: 'INVALID_ASSET'});
  await assert.rejects(openE4BRangeSource(raw, digest(raw), {...identity, revision: 'other'}, base), {
    code: 'INVALID_ASSET'
  });
  const bad = {...inventory, chunks: [[1, file.length, digest(file)]]};
  const badRaw = new TextEncoder().encode(JSON.stringify(bad));
  await assert.rejects(openE4BRangeSource(badRaw, digest(badRaw), identity, base), {code: 'INVALID_ASSET'});
  const corrupt = file.slice();
  corrupt[8] = corrupt[8]! ^ 1;
  const network = installFetch(corrupt);
  try {
    await assert.rejects(openE4BRangeSource(raw, digest(raw), identity, base), {code: 'INVALID_ASSET'});
  } finally {
    network.restore();
  }
});

test('packs odd BF16 tensor elements exactly as the native TVM importer expects', async () => {
  const header = new TextEncoder().encode(JSON.stringify({weight: {dtype: 'BF16', shape: [3], data_offsets: [0, 6]}}));
  const file = new Uint8Array(8 + header.length + 6);
  new DataView(file.buffer).setBigUint64(0, BigInt(header.length), true);
  file.set(header, 8);
  file.set([0x34, 0x12, 0x78, 0x56, 0xbc, 0x9a], 8 + header.length);
  const identity = {
    repository: 'test/model',
    revision: 'test',
    file: 'weights.safetensors',
    bytes: file.length,
    sha256: digest(file),
    dtype: 'BF16'
  };
  const inventory = {
    format: 'web-decision-strands-gemma4-v1-e4b-source-v1',
    ...identity,
    headerBytes: 8 + header.length,
    chunks: [[0, file.length, digest(file)]],
    tensors: {weight: {offset: 8 + header.length, length: 6, shape: [3], dtype: 'BF16'}}
  };
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base);
    const values = await source.readGraphTensor('weight', [3], 'BF16');
    assert.ok(values instanceof Uint32Array);
    assert.deepEqual([...values], [0x56781234, 0x00009abc]);
    source.dispose();
  } finally {
    network.restore();
  }
});

test('abort and disposal stop an in-flight source read with the original reason', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base);
    globalThis.fetch = async (_input, init) =>
      new Promise((_resolve, reject) => {
        const signal = init?.signal;
        if (!signal) throw new Error('Missing abort signal');
        signal.addEventListener('abort', () => reject(signal.reason), {once: true});
      });
    const controller = new AbortController();
    const reason = new Error('caller stopped');
    const pending = source.readTensor('first', controller.signal);
    controller.abort(reason);
    await assert.rejects(pending, (error) => error === reason);
    const duringDispose = source.readTensor('first');
    source.dispose();
    await assert.rejects(duringDispose, {code: 'SESSION_CLOSED'});
  } finally {
    network.restore();
  }
});

test('source identity and inventory are snapshotted before asynchronous verification', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const expected = digest(raw);
  const mutableBase = new URL(base);
  const network = installFetch(file);
  try {
    const pending = openE4BRangeSource(raw, expected, identity, mutableBase);
    raw.fill(0);
    identity.revision = 'modified';
    mutableBase.pathname = '/changed/';
    const source = await pending;
    assert.deepEqual(await source.readTensor('second'), Uint8Array.from([8, 9, 10, 11]));
    source.dispose();
  } finally {
    network.restore();
  }
});

test('embedding rows preserve all selected IDs across range boundaries without duplicate reads', async () => {
  const name = 'model.language_model.embed_tokens.weight';
  const layerName = 'model.language_model.embed_tokens_per_layer.weight';
  const rowBytes = 2560 * 2;
  const dataLength = 262144 * rowBytes;
  const layerLength = 262144 * 42 * 256 * 2;
  const header = new TextEncoder().encode(
    JSON.stringify({
      [name]: {dtype: 'BF16', shape: [262144, 2560], data_offsets: [0, dataLength]},
      [layerName]: {dtype: 'BF16', shape: [262144, 42 * 256], data_offsets: [dataLength, dataLength + layerLength]}
    })
  );
  const headerBytes = 8 + header.length;
  const total = headerBytes + dataLength + layerLength;
  const chunkSize = 4 * 1024 * 1024;
  const layerPosition = headerBytes + dataLength + 41 * 256 * 2;
  const markers = [0, 819].map((id) => ({position: headerBytes + id * rowBytes, bytes: [0x80, 0x3f, 0x00, 0xc0]}));
  markers.push({position: layerPosition, bytes: [0x40, 0x40, 0x80, 0xbf]}); // BF16 3.0, -1.0
  const makeChunk = (start: number, length: number) => {
    const data = new Uint8Array(length);
    if (start === 0) {
      new DataView(data.buffer).setBigUint64(0, BigInt(header.length), true);
      data.set(header, 8);
    }
    for (const {position, bytes: marker} of markers) {
      for (let index = 0; index < marker.length; index++)
        if (position + index >= start && position + index < start + length)
          data[position + index - start] = marker[index]!;
    }
    return data;
  };
  const zeroDigest = digest(new Uint8Array(chunkSize));
  const chunks: [number, number, string][] = [];
  for (let offset = 0; offset < total; offset += chunkSize) {
    const length = Math.min(chunkSize, total - offset);
    const needsBytes =
      offset < 2 * chunkSize || (layerPosition >= offset && layerPosition < offset + length) || length !== chunkSize;
    chunks.push([offset, length, needsBytes ? digest(makeChunk(offset, length)) : zeroDigest]);
  }
  const identity = {
    repository: 'test/virtual',
    revision: 'test',
    file: 'weights.safetensors',
    bytes: total,
    sha256: '0'.repeat(64),
    dtype: 'BF16'
  };
  const inventory = {
    format: 'web-decision-strands-gemma4-v1-e4b-source-v1',
    ...identity,
    headerBytes,
    chunks,
    tensors: {
      [name]: {offset: headerBytes, length: dataLength, shape: [262144, 2560], dtype: 'BF16'},
      [layerName]: {offset: headerBytes + dataLength, length: layerLength, shape: [262144, 42 * 256], dtype: 'BF16'}
    }
  };
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const original = globalThis.fetch;
  let requests = 0;
  globalThis.fetch = async (_url, init) => {
    requests++;
    const match = /^bytes=(\d+)-(\d+)$/u.exec(new Headers(init?.headers).get('range') ?? '');
    if (!match) throw new Error('Missing range');
    const start = Number(match[1]),
      end = Number(match[2]);
    return new Response(makeChunk(start, end - start + 1), {
      status: 206,
      headers: {'content-range': `bytes ${start}-${end}/${total}`}
    });
  };
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base);
    const before = requests;
    const values = await source.readEmbeddingRows([819, 0, 819]);
    assert.equal(values.length, 3 * 2560);
    for (const index of [0, 2560, 5120]) assert.deepEqual(Array.from(values.subarray(index, index + 3)), [1, -2, 0]);
    assert.equal(requests - before, 2);
    const beforeLayer = requests;
    const layers = await source.readEmbeddingRows([0, 0], 41);
    assert.equal(layers.length, 512);
    assert.deepEqual(Array.from(layers.subarray(0, 3)), [3, -1, 0]);
    assert.deepEqual(Array.from(layers.subarray(256, 259)), [3, -1, 0]);
    assert.equal(requests - beforeLayer, 1);
    const beforeAllLayers = requests;
    for (let layer = 0; layer < 42; layer++) await source.readEmbeddingRows([0], layer);
    assert.equal(requests - beforeAllLayers, 0, 'verified embedding ranges are reused without persistent cache');
    source.releaseCachedMemory();
    await source.readEmbeddingRows([0], 0);
    assert.equal(requests - beforeAllLayers, 1, 'release discards the transient range');
    await assert.rejects(source.readEmbeddingRows([262144]), {code: 'INVALID_INPUT'});
    await assert.rejects(source.readEmbeddingRows([0], 42), {code: 'INVALID_ASSET'});
    source.dispose();
    const persistent = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: cache()});
    const beforePersistent = requests;
    for (let layer = 0; layer < 42; layer++) await persistent.readEmbeddingRows([0], layer);
    assert.equal(requests - beforePersistent, 1, 'persistent cache avoids repeated fetches');
    persistent.dispose();
  } finally {
    globalThis.fetch = original;
  }
});

test(
  'actual pinned head inventory reads original F32 tensor over verified range requests',
  {skip: !process.env.E4B_HEAD_INVENTORY || !process.env.E4B_HEAD_FILE},
  async () => {
    const raw = await readFile(process.env.E4B_HEAD_INVENTORY!);
    const file = await readFile(process.env.E4B_HEAD_FILE!);
    const network = installFetch(file);
    try {
      const source = await openE4BRangeSource(
        raw,
        '7fa8c94a9dc4af9c7226aa2d5893bd98548bd8e5aa5bf38c4037f7abf818c885',
        e4bV1SourceIdentity('head'),
        base
      );
      const actual = await source.readTensor('k.bias');
      const inventory = JSON.parse(raw.toString());
      const descriptor = inventory.tensors['k.bias'];
      assert.deepEqual(
        actual,
        Uint8Array.from(file.subarray(descriptor.offset, descriptor.offset + descriptor.length))
      );
      if (process.env.E4B_HEAD_BINDINGS) {
        const description = await readFile(process.env.E4B_HEAD_BINDINGS);
        const spec = JSON.parse(description.toString());
        const unavailable = {
          async readGraphTensor(): Promise<never> {
            throw new Error('Unexpected source');
          }
        };
        const weights = await loadE4BStageWeights(description, digest(description), 'head', spec.head_ir_sha256, {
          head: source,
          adapter: unavailable,
          base: unavailable
        });
        assert.equal(weights.length, 6);
      }
      source.dispose();
    } finally {
      network.restore();
    }
  }
);

test('quota failure reuses a bounded verified range until memory is explicitly released', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const unavailable = {
    async match() {
      return undefined;
    },
    async put() {
      throw new DOMException('storage full', 'QuotaExceededError');
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: unavailable});
    const expected = Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7]);
    assert.deepEqual(await source.readTensor('first'), expected);
    const afterFirst = network.count();
    assert.deepEqual(await source.readTensor('first'), expected);
    assert.equal(network.count(), afterFirst, 'repeated access must reuse the verified range');
    source.releaseCachedMemory();
    assert.deepEqual(await source.readTensor('first'), expected);
    assert.ok(network.count() > afterFirst, 'explicit release must discard the in-memory fallback');
    source.dispose();
  } finally {
    network.restore();
  }
});

test('transient fallback evicts old ranges and never exceeds its two-range budget', async () => {
  const chunk = 6 * 1024 * 1024;
  const header = new TextEncoder().encode(
    JSON.stringify({weights: {dtype: 'F32', shape: [(chunk * 3) / 4], data_offsets: [0, chunk * 3]}})
  );
  const file = new Uint8Array(8 + header.length + 3 * chunk);
  for (let offset = 0; offset < file.length; offset += chunk)
    file.fill(Math.floor(offset / chunk), offset, Math.min(offset + chunk, file.length));
  new DataView(file.buffer).setBigUint64(0, BigInt(header.length), true);
  file.set(header, 8);
  const identity = {
    repository: 'test/model',
    revision: 'test',
    file: 'weights.safetensors',
    bytes: file.length,
    sha256: digest(file),
    dtype: 'F32'
  };
  const chunks: [number, number, string][] = [];
  for (let offset = 0; offset < file.length; offset += chunk) {
    const part = file.subarray(offset, Math.min(offset + chunk, file.length));
    chunks.push([offset, part.length, digest(part)]);
  }
  const inventory = {
    format: 'web-decision-strands-gemma4-v1-e4b-source-v1',
    ...identity,
    headerBytes: 8 + header.length,
    chunks,
    tensors: {weights: {offset: 8 + header.length, length: chunk * 3, shape: [(chunk * 3) / 4], dtype: 'F32'}}
  };
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const unavailable = {
    async match() {
      return undefined;
    },
    async put() {
      throw new DOMException('storage full', 'QuotaExceededError');
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: unavailable});
    await source.readTensorRange('weights', 0, 1);
    await source.readTensorRange('weights', chunk, 1);
    await source.readTensorRange('weights', 2 * chunk, 1);
    const afterThree = network.count();
    await source.readTensorRange('weights', 2 * chunk, 1);
    assert.equal(network.count(), afterThree, 'most recent range remains in memory');
    await source.readTensorRange('weights', 0, 1);
    assert.equal(network.count(), afterThree + 1, 'oldest range is evicted to stay within budget');
    source.dispose();
  } finally {
    network.restore();
  }
});

test('transient fallback never claims offline readiness and can recover after quota is freed', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const entries = new Map<string, Response>();
  let full = true;
  const storage = {
    async match(key: string) {
      return entries.get(key)?.clone();
    },
    async put(key: string, value: Response) {
      if (full) throw new DOMException('storage full', 'QuotaExceededError');
      entries.set(key, value.clone());
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  try {
    const source = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: storage});
    await source.readTensor('first');
    await assert.rejects(source.prepareWeightsOffline(), {code: 'ASSET_LOAD_FAILED'});
    assert.equal(await source.hasCompleteOfflineWeights(), false);
    full = false;
    await source.prepareWeightsOffline();
    assert.equal(await source.hasCompleteOfflineWeights(), true);
    source.dispose();
    const requests = network.count();
    const offline = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: storage, offline: true});
    assert.deepEqual(await offline.readTensor('first'), Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7]));
    assert.equal(network.count(), requests);
    offline.dispose();
  } finally {
    network.restore();
  }
});

test('transient ranges are owned and released independently by each source session', async () => {
  const {file, identity, inventory} = sample();
  const raw = new TextEncoder().encode(JSON.stringify(inventory));
  const unavailable = {
    async match() {
      return undefined;
    },
    async put() {
      throw new DOMException('storage full', 'QuotaExceededError');
    }
  } as unknown as AssetCache;
  const network = installFetch(file);
  try {
    const first = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: unavailable});
    const second = await openE4BRangeSource(raw, digest(raw), identity, base, {cache: unavailable});
    await first.readTensor('first');
    await second.readTensor('first');
    const warm = network.count();
    first.releaseCachedMemory();
    await second.readTensor('first');
    assert.equal(network.count(), warm, 'releasing one session must not evict another');
    await first.readTensor('first');
    assert.ok(network.count() > warm);
    first.dispose();
    const afterFirstDispose = network.count();
    await second.readTensor('first');
    assert.equal(network.count(), afterFirstDispose, 'disposing one session must not evict another');
    second.dispose();
    await assert.rejects(second.readTensor('first'), {code: 'SESSION_CLOSED'});
  } finally {
    network.restore();
  }
});

// Internal E4B v1 source prototype. This does not register or expose a model.
import {sha256, type AssetCache} from '../assets.js';
import {WebDecisionError} from '../kev.js';
import {parseSafetensorsHeader} from '../kanana/safetensors.mjs';
import {readVerifiedRange} from './range-reader.mjs';
import {RangeCacheTransaction, type RangeCacheSpec} from './range-cache.mjs';

type Range = readonly [number, number, string];
type Tensor = Readonly<{offset: number; length: number; shape: readonly number[]; dtype: string}>;
type Inventory = Readonly<{
  format: string;
  repository: string;
  revision: string;
  file: string;
  bytes: number;
  sha256: string;
  dtype: string;
  headerBytes: number;
  chunks: readonly Range[];
  tensors: Readonly<Record<string, Tensor>>;
}>;
type Identity = Pick<Inventory, 'repository' | 'revision' | 'file' | 'bytes' | 'sha256' | 'dtype'>;
type Options = Readonly<{cache?: AssetCache | null; offline?: boolean; signal?: AbortSignal | null}>;
const FORMAT = 'web-decision-strands-gemma4-v1-e4b-source-v1';
const MAX_CHUNK = 8 * 1024 * 1024;
// Reusable verified ranges may retain at most 16 MiB per source and session.
// Three sources can use at most 48 MiB; release and dispose clear these bytes.
const MAX_TRANSIENT_BYTES = 16 * 1024 * 1024;
const invalid = (message: string) => new WebDecisionError('INVALID_ASSET', message);

const BASE = {
  repository: 'google/gemma-4-E4B-it',
  revision: 'ee0ef6023621cff504d758262d4e04895a5af4a2',
  file: 'model.safetensors',
  bytes: 15992595884,
  sha256: 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503',
  dtype: 'BF16'
} as const;
const ADAPTER = {
  repository: 'StrandsAgents/strands-decider-E4B-gemma4-v1-2610',
  revision: '1344d44397c457f3be34b8ff15c593b41248c6bf',
  file: 'lora/adapter_model.safetensors',
  bytes: 418644768,
  sha256: '0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944',
  dtype: 'F32'
} as const;
const HEAD = {
  ...ADAPTER,
  file: 'head.safetensors',
  bytes: 15755752,
  sha256: '609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113'
} as const;

function validateInventory(inventory: Inventory, identity: Identity) {
  if (
    !inventory ||
    inventory.format !== FORMAT ||
    Object.entries(identity).some(([key, value]) => inventory[key as keyof Identity] !== value)
  )
    throw invalid('E4B source identity differs from its pinned model.');
  if (
    !Number.isSafeInteger(inventory.headerBytes) ||
    inventory.headerBytes < 8 ||
    inventory.headerBytes > identity.bytes ||
    !Array.isArray(inventory.chunks)
  )
    throw invalid('Invalid E4B source inventory.');
  let end = 0;
  for (const range of inventory.chunks) {
    if (
      !Array.isArray(range) ||
      range.length !== 3 ||
      range[0] !== end ||
      !Number.isSafeInteger(range[1]) ||
      range[1] < 1 ||
      range[1] > MAX_CHUNK ||
      !/^[a-f0-9]{64}$/u.test(range[2])
    )
      throw invalid('Invalid E4B source range.');
    end += range[1];
    if (!Number.isSafeInteger(end) || end > identity.bytes) throw invalid('E4B source ranges exceed the file.');
  }
  if (
    end !== identity.bytes ||
    !inventory.tensors ||
    typeof inventory.tensors !== 'object' ||
    Array.isArray(inventory.tensors)
  )
    throw invalid('Incomplete E4B source inventory.');
}

function findRange(chunks: readonly Range[], offset: number): number {
  let low = 0;
  let high = chunks.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (chunks[middle]![0] + chunks[middle]![1] <= offset) low = middle + 1;
    else high = middle;
  }
  if (low >= chunks.length || chunks[low]![0] > offset) throw invalid('Missing E4B source range.');
  return low;
}

function combineSignals(...signals: (AbortSignal | null | undefined)[]) {
  const controller = new AbortController();
  const sources = [...new Set(signals.filter((value): value is AbortSignal => value != null))];
  const listeners = sources.map((source) => {
    const abort = () => controller.abort(source.reason);
    source.addEventListener('abort', abort, {once: true});
    return {source, abort};
  });
  const aborted = sources.find((source) => source.aborted);
  if (aborted) controller.abort(aborted.reason);
  return {
    signal: controller.signal,
    close() {
      for (const {source, abort} of listeners) source.removeEventListener('abort', abort);
    }
  };
}

function verifyHeader(bytes: Uint8Array, inventory: Inventory) {
  const header = parseSafetensorsHeader(bytes, inventory.bytes);
  if (header.dataOffset !== inventory.headerBytes || header.tensorCount !== Object.keys(inventory.tensors).length)
    throw invalid('E4B source header differs from inventory.');
  for (const tensor of header.tensors) {
    const expected = inventory.tensors[tensor.name];
    if (
      !expected ||
      expected.dtype !== inventory.dtype ||
      expected.dtype !== tensor.dtype ||
      expected.offset !== tensor.offset ||
      expected.length !== tensor.length ||
      !Array.isArray(expected.shape) ||
      expected.shape.length !== tensor.shape.length ||
      expected.shape.some((size, index) => size !== tensor.shape[index])
    )
      throw invalid('E4B source tensor differs from inventory.');
  }
}

function graphWeights(bytes: Uint8Array, dtype: string): Uint32Array | Float32Array {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dtype === 'BF16') {
    if (bytes.length % 2 !== 0) throw invalid('Invalid packed E4B BF16 tensor.');
    const result = new Uint32Array(Math.ceil(bytes.length / 4));
    for (let index = 0; index < result.length; index++) {
      const offset = index * 4;
      result[index] =
        view.getUint16(offset, true) | (offset + 2 < bytes.length ? view.getUint16(offset + 2, true) << 16 : 0);
    }
    return result;
  }
  if (dtype === 'F32') {
    if (bytes.length % 4 !== 0) throw invalid('Invalid E4B F32 tensor.');
    const result = new Float32Array(bytes.length / 4);
    for (let index = 0; index < result.length; index++) result[index] = view.getFloat32(index * 4, true);
    return result;
  }
  throw invalid('Unsupported E4B graph tensor dtype.');
}

type RowPart = {source: number; destination: number; length: number};
function embeddingParts(
  inventory: Inventory,
  tensor: Tensor,
  ids: readonly number[],
  width: number,
  layer: number | undefined
) {
  const groups = new Map<number, RowPart[]>();
  for (let index = 0; index < ids.length; index++) {
    const id = ids[index]!;
    if (!Number.isSafeInteger(id) || id < 0 || id >= tensor.shape[0]!)
      throw new WebDecisionError('INVALID_INPUT', 'Token ID is outside the E4B vocabulary.');
    let offset = tensor.offset + id * tensor.shape[1]! * 2 + (layer ?? 0) * 256 * 2;
    const end = offset + width * 2;
    while (offset < end) {
      const range = findRange(inventory.chunks, offset);
      const [start, length] = inventory.chunks[range]!;
      const size = Math.min(end - offset, start + length - offset);
      const parts = groups.get(range) ?? [];
      parts.push({source: offset - start, destination: index * width * 2 + offset - (end - width * 2), length: size});
      groups.set(range, parts);
      offset += size;
    }
  }
  return groups;
}

/** Internal seam; a caller must supply an independently pinned inventory digest. */
export async function openE4BRangeSource(
  bytes: Uint8Array,
  expectedHash: string,
  identity: Identity,
  base: URL,
  options: Options = {}
) {
  if (
    !(base instanceof URL) ||
    (options.offline !== undefined && typeof options.offline !== 'boolean') ||
    (options.offline && !options.cache)
  )
    throw invalid('Invalid E4B source options.');
  const sourceBase = new URL(base.href);
  const sourceIdentity = {...identity};
  const sourceOptions = {...options};
  const encoded = bytes.slice();
  options.signal?.throwIfAborted();
  if (!/^[a-f0-9]{64}$/u.test(expectedHash) || (await sha256(encoded)) !== expectedHash)
    throw invalid('E4B inventory digest differs.');
  sourceOptions.signal?.throwIfAborted();
  let inventory: Inventory;
  try {
    inventory = JSON.parse(new TextDecoder().decode(encoded)) as Inventory;
  } catch {
    throw invalid('Invalid E4B inventory JSON.');
  }
  validateInventory(inventory, sourceIdentity);
  const closed = new AbortController();
  const transient = new Map<string, ArrayBuffer>();
  let transientBytes = 0;
  function clearTransient() {
    transient.clear();
    transientBytes = 0;
  }
  function cachedTransient(digest: string) {
    const bytes = transient.get(digest);
    if (bytes) {
      transient.delete(digest);
      transient.set(digest, bytes);
    }
    return bytes;
  }
  function rememberTransient(digest: string, bytes: ArrayBuffer) {
    const previous = transient.get(digest);
    if (previous) {
      transient.delete(digest);
      transientBytes -= previous.byteLength;
    }
    while (transientBytes + bytes.byteLength > MAX_TRANSIENT_BYTES) {
      const oldest = transient.keys().next().value as string | undefined;
      if (oldest === undefined) break;
      transientBytes -= transient.get(oldest)!.byteLength;
      transient.delete(oldest);
    }
    if (bytes.byteLength <= MAX_TRANSIENT_BYTES) {
      transient.set(digest, bytes);
      transientBytes += bytes.byteLength;
    }
  }
  const read = async (offset: number, length: number, signal?: AbortSignal | null, retain = false) => {
    closed.signal.throwIfAborted();
    sourceOptions.signal?.throwIfAborted();
    signal?.throwIfAborted();
    if (
      !Number.isSafeInteger(offset) ||
      !Number.isSafeInteger(length) ||
      offset < 0 ||
      length < 0 ||
      offset > inventory.bytes - length
    )
      throw invalid('E4B tensor read exceeds its source.');
    const output = new Uint8Array(length);
    const combined = combineSignals(closed.signal, sourceOptions.signal, signal);
    try {
      for (let cursor = offset; cursor < offset + length;) {
        const [start, size, digest] = inventory.chunks[findRange(inventory.chunks, cursor)]!;
        let range = cachedTransient(digest);
        if (!range) {
          const result = await readVerifiedRange(
            sourceBase,
            {path: inventory.file, totalBytes: inventory.bytes, offset: start, length: size, sha256: digest},
            {cache: sourceOptions.cache, offline: sourceOptions.offline, signal: combined.signal}
          );
          combined.signal.throwIfAborted();
          range = result.bytes;
          if (!result.cachedByHash && (sourceOptions.cache || retain)) rememberTransient(digest, range);
        }
        const count = Math.min(offset + length - cursor, start + size - cursor);
        output.set(new Uint8Array(range, cursor - start, count), cursor - offset);
        cursor += count;
      }
      combined.signal.throwIfAborted();
      return output;
    } finally {
      combined.close();
    }
  };
  verifyHeader(await read(0, inventory.headerBytes), inventory);
  const requiredRanges: RangeCacheSpec[] = inventory.chunks.map(([offset, length, digest]) => ({
    path: inventory.file,
    totalBytes: inventory.bytes,
    offset,
    length,
    sha256: digest
  }));
  async function withOfflineTransaction<T>(
    signal: AbortSignal | null | undefined,
    operation: (transaction: RangeCacheTransaction, signal: AbortSignal) => Promise<T>
  ): Promise<T> {
    closed.signal.throwIfAborted();
    if (!sourceOptions.cache)
      throw new WebDecisionError('ASSET_LOAD_FAILED', 'A cache is required for E4B offline preparation.');
    const combined = combineSignals(sourceOptions.signal, signal, closed.signal);
    const transaction = new RangeCacheTransaction({
      base: sourceBase,
      cache: sourceOptions.cache,
      signal: combined.signal,
      markerId: `strands-gemma4-v1-e4b:${expectedHash}`,
      markerPath: `strands-gemma4-v1-e4b-${expectedHash}.json`
    });
    try {
      await transaction.open();
      transaction.require(requiredRanges);
      transaction.seal();
      return await operation(transaction, combined.signal);
    } finally {
      transaction.dispose();
      combined.close();
    }
  }
  async function prepareWeightsOffline({
    signal,
    onProgress
  }: {signal?: AbortSignal | null; onProgress?: (bytes: number, total: number) => void} = {}) {
    if (sourceOptions.offline)
      throw new WebDecisionError('ASSET_LOAD_FAILED', 'Offline weight preparation requires network access.');
    await withOfflineTransaction(signal, async (transaction, combined) => {
      let loaded = 0;
      for (const range of requiredRanges) {
        combined.throwIfAborted();
        if (!(await transaction.read(sourceBase, range, {signal: combined})).cachedByHash)
          throw new WebDecisionError('ASSET_LOAD_FAILED', 'An E4B range could not be cached.');
        loaded += range.length;
        onProgress?.(loaded, inventory.bytes);
      }
      if (!(await transaction.commit({signal: combined})))
        throw new WebDecisionError('ASSET_LOAD_FAILED', 'E4B offline weights could not be committed.');
    });
  }
  async function hasCompleteOfflineWeights(signal?: AbortSignal | null) {
    return withOfflineTransaction(signal, (transaction, combined) =>
      transaction.hasCommittedRanges({signal: combined})
    );
  }
  async function verifyOfflineWeights(signal?: AbortSignal | null) {
    return withOfflineTransaction(signal, async (transaction, combined) => {
      if (!(await transaction.hasCommittedRanges({signal: combined}))) return false;
      for (const range of requiredRanges) {
        try {
          await readVerifiedRange(sourceBase, range, {cache: sourceOptions.cache, offline: true, signal: combined});
        } catch {
          combined.throwIfAborted();
          return false;
        }
      }
      return true;
    });
  }
  return {
    identity: Object.freeze({...sourceIdentity}),
    weightBytes: inventory.bytes,
    prepareWeightsOffline,
    hasCompleteOfflineWeights,
    verifyOfflineWeights,
    async readGraphTensorSlice(
      name: string,
      offset: number,
      length: number,
      shape: readonly number[],
      dtype: 'BF16' | 'F32',
      signal?: AbortSignal | null
    ) {
      const tensor = inventory.tensors[name];
      const elementBytes = dtype === 'BF16' ? 2 : 4;
      const elements = shape.reduce((product, dimension) => product * dimension, 1);
      if (
        !tensor ||
        !Object.hasOwn(inventory.tensors, name) ||
        tensor.dtype !== dtype ||
        !shape.every((dimension) => Number.isSafeInteger(dimension) && dimension >= 0) ||
        !Number.isSafeInteger(elements) ||
        elements * elementBytes !== length ||
        !Number.isSafeInteger(offset) ||
        offset < 0 ||
        offset % elementBytes !== 0 ||
        offset > tensor.length - length
      )
        throw invalid('Invalid E4B graph tensor slice.');
      return graphWeights(await read(tensor.offset + offset, length, signal), dtype);
    },
    async readEmbeddingRows(ids: readonly number[] | Int32Array, layer?: number, signal?: AbortSignal | null) {
      const perLayer = layer !== undefined;
      const name = perLayer
        ? 'model.language_model.embed_tokens_per_layer.weight'
        : 'model.language_model.embed_tokens.weight';
      const tensor = inventory.tensors[name];
      const width = perLayer ? 256 : 2560;
      if (
        !tensor ||
        tensor.dtype !== 'BF16' ||
        tensor.shape.length !== 2 ||
        tensor.shape[0] !== 262144 ||
        tensor.shape[1] !== (perLayer ? 42 * 256 : 2560) ||
        (perLayer && (!Number.isInteger(layer) || layer < 0 || layer >= 42))
      )
        throw invalid('Invalid E4B embedding source.');
      const groups = embeddingParts(inventory, tensor, Array.from(ids), width, layer);
      const bytes = new Uint8Array(ids.length * width * 2);
      for (const [index, parts] of groups) {
        const [start, length] = inventory.chunks[index]!;
        const chunk = await read(start, length, signal, true);
        for (const part of parts) bytes.set(chunk.subarray(part.source, part.source + part.length), part.destination);
      }
      const view = new DataView(bytes.buffer);
      const output = new Float32Array(ids.length * width);
      const bits = new Uint32Array(output.buffer);
      for (let index = 0; index < bits.length; index++) bits[index] = view.getUint16(index * 2, true) << 16;
      return output;
    },
    async readGraphTensor(name: string, shape: readonly number[], dtype: 'BF16' | 'F32', signal?: AbortSignal | null) {
      const tensor = inventory.tensors[name];
      if (
        !tensor ||
        !Object.hasOwn(inventory.tensors, name) ||
        tensor.dtype !== dtype ||
        tensor.shape.length !== shape.length ||
        tensor.shape.some((value, index) => value !== shape[index])
      )
        throw invalid('E4B graph binding differs from the source tensor.');
      return graphWeights(await read(tensor.offset, tensor.length, signal), dtype);
    },
    async readTensor(name: string, signal?: AbortSignal | null) {
      const tensor = inventory.tensors[name];
      if (!tensor || !Object.hasOwn(inventory.tensors, name)) throw invalid('Unknown E4B source tensor.');
      return read(tensor.offset, tensor.length, signal);
    },
    async readTensorRange(name: string, offset: number, length: number, signal?: AbortSignal | null) {
      const tensor = inventory.tensors[name];
      if (
        !tensor ||
        !Object.hasOwn(inventory.tensors, name) ||
        !Number.isSafeInteger(offset) ||
        !Number.isSafeInteger(length) ||
        offset < 0 ||
        length < 0 ||
        offset > tensor.length - length
      )
        throw invalid('Invalid E4B tensor range.');
      return read(tensor.offset + offset, length, signal);
    },
    releaseCachedMemory() {
      clearTransient();
    },
    dispose() {
      clearTransient();
      closed.abort(new WebDecisionError('SESSION_CLOSED', 'E4B source is closed.'));
    }
  };
}

/** Internal model identity; inventories still require their own final pinned SHA. */
export function e4bV1SourceIdentity(kind: 'base' | 'adapter' | 'head') {
  if (kind === 'base') return BASE;
  if (kind === 'adapter') return ADAPTER;
  if (kind === 'head') return HEAD;
  throw invalid('Unknown E4B source kind.');
}

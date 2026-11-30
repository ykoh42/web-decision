// Internal candidate: binding descriptions must be pinned with their exact graph before use.
import {sha256} from '../assets.js';
import {WebDecisionError} from '../kev.js';

type GraphArray = Uint32Array | Float32Array;
type Source = Readonly<{
  readGraphTensor(
    name: string,
    shape: readonly number[],
    dtype: 'BF16' | 'F32',
    signal?: AbortSignal | null
  ): Promise<GraphArray>;
  readGraphTensorSlice?(
    name: string,
    offset: number,
    length: number,
    shape: readonly number[],
    dtype: 'BF16' | 'F32',
    signal?: AbortSignal | null
  ): Promise<GraphArray>;
}>;
export type E4BGraphBinding = Readonly<{
  argument: string;
  source: 'base' | 'adapter' | 'head';
  tensor: string;
  source_shape: readonly number[];
  source_dtype: 'torch.bfloat16' | 'torch.float32';
  source_slice?: Readonly<{offset: number; length: number}>;
  graph_shape: readonly number[];
  graph_dtype: 'uint32' | 'float32';
  sha256: string;
}>;

async function loadBinding(
  binding: E4BGraphBinding,
  sources: Readonly<Record<E4BGraphBinding['source'], Source>>,
  signal?: AbortSignal | null
): Promise<GraphArray> {
  const dtype =
    binding.source_dtype === 'torch.bfloat16' ? 'BF16' : binding.source_dtype === 'torch.float32' ? 'F32' : null;
  const graphDtype = dtype === 'BF16' ? 'uint32' : 'float32';
  if (!dtype || binding.graph_dtype !== graphDtype || !Object.hasOwn(sources, binding.source))
    throw new WebDecisionError('INVALID_ASSET', 'Unsupported E4B graph binding.');
  const source = sources[binding.source];
  let weights: GraphArray;
  if (binding.source_slice) {
    if (!source.readGraphTensorSlice)
      throw new WebDecisionError('INVALID_ASSET', 'E4B source cannot read a graph tensor slice.');
    weights = await source.readGraphTensorSlice(
      binding.tensor,
      binding.source_slice.offset,
      binding.source_slice.length,
      binding.source_shape,
      dtype,
      signal
    );
  } else {
    weights = await source.readGraphTensor(binding.tensor, binding.source_shape, dtype, signal);
  }
  const count = binding.graph_shape.reduce((product, dimension) => product * dimension, 1);
  if (
    !binding.graph_shape.every((dimension) => Number.isSafeInteger(dimension) && dimension >= 0) ||
    !Number.isSafeInteger(count) ||
    count !== weights.length ||
    (dtype === 'BF16' ? !(weights instanceof Uint32Array) : !(weights instanceof Float32Array)) ||
    (await sha256(weights)) !== binding.sha256
  )
    throw new WebDecisionError('INVALID_ASSET', 'E4B graph parameter differs from its binding.');
  return weights;
}

export async function loadE4BGraphWeights(
  bindings: readonly E4BGraphBinding[],
  sources: Readonly<Record<E4BGraphBinding['source'], Source>>,
  signal?: AbortSignal | null
): Promise<readonly GraphArray[]> {
  const names = new Set<string>();
  const result: GraphArray[] = [];
  for (const binding of bindings) {
    signal?.throwIfAborted();
    if (!binding.argument || names.has(binding.argument) || !/^[a-f0-9]{64}$/u.test(binding.sha256))
      throw new WebDecisionError('INVALID_ASSET', 'Invalid E4B graph binding.');
    names.add(binding.argument);
    result.push(await loadBinding(binding, sources, signal));
  }
  signal?.throwIfAborted();
  return result;
}

/** Match an independently pinned binding file to its exact diagnostic TVM IR. */
export async function loadE4BStageWeights(
  description: Uint8Array,
  expectedSha: string,
  stage: 'project' | 'tail' | 'per_layer' | 'norm' | 'head',
  expectedIrSha: string,
  sources: Readonly<Record<E4BGraphBinding['source'], Source>>,
  signal?: AbortSignal | null
): Promise<readonly GraphArray[]> {
  signal?.throwIfAborted();
  const snapshot = description.slice();
  if (
    !/^[a-f0-9]{64}$/u.test(expectedSha) ||
    !/^[a-f0-9]{64}$/u.test(expectedIrSha) ||
    (await sha256(snapshot)) !== expectedSha
  )
    throw new WebDecisionError('INVALID_ASSET', 'E4B binding description digest differs.');
  let manifest: Record<string, unknown>;
  try {
    manifest = JSON.parse(new TextDecoder().decode(snapshot)) as Record<string, unknown>;
  } catch {
    throw new WebDecisionError('INVALID_ASSET', 'Invalid E4B binding description.');
  }
  if (!manifest || manifest[`${stage}_ir_sha256`] !== expectedIrSha || !Array.isArray(manifest[stage]))
    throw new WebDecisionError('INVALID_ASSET', 'E4B binding description does not match the graph.');
  return loadE4BGraphWeights(manifest[stage] as E4BGraphBinding[], sources, signal);
}

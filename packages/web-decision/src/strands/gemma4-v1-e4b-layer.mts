// Internal E4B v1 layer executor. The caller must pin the actual WASM and bindings.
import type {DLDevice, Instance, Tensor, VirtualMachine} from '../runtime/tvm-types.js';
import {WebDecisionError} from '../kev.js';
import {withGemma4V2Cleanup} from './gemma4-v2-cleanup.mjs';
import {loadE4BStageWeights, type E4BGraphBinding} from './gemma4-v1-e4b-bindings.mjs';

type OwnedTensor = Tensor & {dispose(): void};
type Runtime = Instance & {detachFromCurrentScope<T extends OwnedTensor>(value: T): T};
type Sources = Parameters<typeof loadE4BStageWeights>[4];
type Stage = 'project' | 'tail';
type Manifest = Readonly<{bytes: Uint8Array; sha256: string; irSha256: string}>;
type Shared = Readonly<{key: OwnedTensor; value: OwnedTensor}>;
type Dependencies = Readonly<{runtime: Runtime; device: DLDevice; vm: VirtualMachine; sources: Sources}>;
type LayerInput = Readonly<{
  index: number;
  hidden: OwnedTensor;
  perLayer: Tensor;
  cosine: Tensor;
  sine: Tensor;
  shared?: Shared;
  prefix?: Shared;
  captureKeyValues?: boolean;
  retainShared: boolean;
  project: Manifest;
  tail: Manifest;
  signal?: AbortSignal | null;
}>;
type Tuple = {get(index: number): OwnedTensor};
const TILE = 64;

function family(index: number) {
  const full = index % 6 === 5;
  return {name: full ? 'full' : 'sliding', representative: index < 24 ? (full ? 5 : 0) : full ? 29 : 24};
}

async function stageParameters(
  deps: Dependencies,
  manifest: Manifest,
  stage: Stage,
  layer: number,
  signal?: AbortSignal | null
) {
  const snapshot = manifest.bytes.slice();
  const weights = await loadE4BStageWeights(snapshot, manifest.sha256, stage, manifest.irSha256, deps.sources, signal);
  const description = JSON.parse(new TextDecoder().decode(snapshot)) as Record<Stage, E4BGraphBinding[]> & {
    layer: number;
  };
  if (description.layer !== layer)
    throw new WebDecisionError('INVALID_ASSET', 'E4B layer binding has the wrong index.');
  return {weights, bindings: description[stage]};
}

function upload(deps: Dependencies, stage: Awaited<ReturnType<typeof stageParameters>>): Tensor[] {
  return stage.weights.map((weight, index) => {
    const binding = stage.bindings[index]!;
    return deps.runtime.empty([...binding.graph_shape], binding.graph_dtype, deps.device).copyFrom(weight);
  });
}

function release(owned: Set<OwnedTensor>, tensor: OwnedTensor) {
  if (owned.delete(tensor)) tensor.dispose();
}

function cleanup(owned: Set<OwnedTensor>) {
  let error: unknown;
  let failed = false;
  for (const tensor of owned) {
    try {
      tensor.dispose();
    } catch (cause) {
      if (!failed) {
        failed = true;
        error = cause;
      }
    }
  }
  owned.clear();
  if (failed) throw error;
}

async function scoped<T>(deps: Dependencies, work: () => Promise<T>) {
  deps.runtime.beginScope();
  return withGemma4V2Cleanup(work, () => deps.runtime.endScope());
}

function detach(deps: Dependencies, owned: Set<OwnedTensor>, tensor: OwnedTensor) {
  const value = deps.runtime.detachFromCurrentScope(tensor);
  owned.add(value);
  return value;
}

async function combine(deps: Dependencies, owned: Set<OwnedTensor>, parts: OwnedTensor[], signal?: AbortSignal | null) {
  let current = parts;
  while (current.length > 1) {
    const next: OwnedTensor[] = [];
    for (let index = 0; index < current.length; index += 2) {
      signal?.throwIfAborted();
      const left = current[index]!,
        right = current[index + 1];
      if (!right) {
        next.push(left);
        continue;
      }
      const joined = await scoped(deps, async () => {
        const result = deps.vm.getFunction('concat_main')(left, right) as OwnedTensor;
        await deps.device.sync();
        signal?.throwIfAborted();
        return detach(deps, owned, result);
      });
      release(owned, left);
      release(owned, right);
      next.push(joined);
    }
    current = next;
  }
  return current[0]!;
}

async function computeTiles(
  deps: Dependencies,
  input: LayerInput,
  query: Tensor,
  keys: Shared,
  tailWeights: Tensor[],
  kind: ReturnType<typeof family>,
  owned: Set<OwnedTensor>
) {
  const length = input.hidden.shape[1]!;
  const total = keys.key.shape[2]!;
  const start = total - length;
  if (!Number.isSafeInteger(length) || length < 1 || !Number.isSafeInteger(total) || start < 0 || total > 0x7fffffff)
    throw new WebDecisionError('DEVICE_RESOURCE_LIMIT', 'E4B graph positions exceed device representation.');
  const valid = deps.runtime.empty([1, total], 'int32', deps.device).copyFrom(new Int32Array(total).fill(1));
  const parts: OwnedTensor[] = [];
  for (let offset = 0; offset < length; offset += TILE) {
    input.signal?.throwIfAborted();
    const count = Math.min(TILE, length - offset);
    parts.push(
      await scoped(deps, async () => {
        const sliceStart = deps.runtime.empty([1], 'int32', deps.device).copyFrom(Int32Array.of(offset));
        const template = deps.runtime.empty([1, count], 'float32', deps.device);
        const queryTile = deps.vm.getFunction(`query_slice_${kind.name}_main`)(query, sliceStart, template);
        const hiddenTile = deps.vm.getFunction('hidden_slice_main')(input.hidden, sliceStart, template);
        const perTile = deps.vm.getFunction('per_slice_main')(input.perLayer, sliceStart, template);
        const position = deps.runtime.empty([], 'int32', deps.device).copyFrom(Int32Array.of(start + offset));
        const attention = deps.vm.getFunction(`attention_${kind.name}_main`)(
          queryTile,
          keys.key,
          keys.value,
          valid,
          position
        );
        const result = deps.vm.getFunction(`tail${kind.representative}_main`)(
          hiddenTile,
          perTile,
          attention,
          ...tailWeights
        ) as OwnedTensor;
        await deps.device.sync();
        input.signal?.throwIfAborted();
        return detach(deps, owned, result);
      })
    );
  }
  return combine(deps, owned, parts, input.signal);
}

/** Runs one complete layer; output tensors transfer to the caller on success. */
export async function runE4BV1Layer(
  deps: Dependencies,
  input: LayerInput
): Promise<{hidden: OwnedTensor; shared?: Shared}> {
  if (
    !Number.isInteger(input.index) ||
    input.index < 0 ||
    input.index >= 42 ||
    Boolean(input.shared) !== input.index >= 24 ||
    (input.prefix !== undefined && input.index >= 24) ||
    (input.captureKeyValues === true && (input.index >= 24 || input.prefix !== undefined)) ||
    input.retainShared !== (input.index === 22 || input.index === 23)
  )
    throw new Error('Invalid E4B decoder layer configuration.');
  const kind = family(input.index);
  if (input.prefix) {
    const width = kind.name === 'sliding' ? 256 : 512;
    const {key, value} = input.prefix;
    if (
      key === value ||
      key.shape.length !== 4 ||
      value.shape.length !== 4 ||
      key.shape[0] !== 1 ||
      key.shape[1] !== 2 ||
      key.shape[2]! < 1 ||
      key.shape[3] !== width ||
      key.shape.some((dimension, index) => dimension !== value.shape[index])
    )
      throw new Error('Invalid E4B prefix key/value shape.');
  }
  const project = await stageParameters(deps, input.project, 'project', input.index, input.signal);
  const tail = await stageParameters(deps, input.tail, 'tail', input.index, input.signal);
  input.signal?.throwIfAborted();
  const owned = new Set<OwnedTensor>();
  try {
    const result = await scoped(deps, async () => {
      const projectWeights = upload(deps, project);
      const tailWeights = upload(deps, tail);
      const projected = deps.vm.getFunction(`project${kind.representative}_main`)(
        input.hidden,
        input.cosine,
        input.sine,
        ...projectWeights
      );
      const values = input.shared ? null : (projected as Tuple);
      const query = input.shared ? (projected as OwnedTensor) : values!.get(0);
      const projectedKeys = input.shared ?? {key: values!.get(1), value: values!.get(2)};
      const keys = input.prefix
        ? {
            key: deps.vm.getFunction(`kv_concat_${kind.name}_main`)(input.prefix.key, projectedKeys.key) as OwnedTensor,
            value: deps.vm.getFunction(`kv_concat_${kind.name}_main`)(
              input.prefix.value,
              projectedKeys.value
            ) as OwnedTensor
          }
        : projectedKeys;
      const hidden = await computeTiles(deps, input, query, keys, tailWeights, kind, owned);
      if (!input.retainShared && !input.captureKeyValues) return {hidden};
      if (input.shared) throw new Error('Cannot retain borrowed E4B shared KV.');
      return {hidden, shared: {key: detach(deps, owned, keys.key), value: detach(deps, owned, keys.value)}};
    });
    owned.delete(result.hidden);
    if (result.shared) {
      owned.delete(result.shared.key);
      owned.delete(result.shared.value);
    }
    cleanup(owned);
    return result;
  } catch (error) {
    try {
      cleanup(owned);
    } catch {
      /* Keep the inference error. */
    }
    throw error;
  }
}

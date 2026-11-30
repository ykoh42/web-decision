// Internal E4B v1 runner. A loader must verify the graph and every binding pin.
import type {DLDevice, Instance, Tensor, VirtualMachine} from '../runtime/tvm-types.js';
import {withGemma4V2Cleanup} from './gemma4-v2-cleanup.mjs';
import {runE4BV1Decoder, runE4BV1Prefix} from './gemma4-v1-e4b-decoder.mjs';
import {runE4BV1Layer} from './gemma4-v1-e4b-layer.mjs';
import {withE4BStage} from './gemma4-v1-e4b-stage.mjs';
import type {Gemma4V1E4BOwnedRunner} from './gemma4-v1-e4b-session.mjs';

type Owned = Tensor & {dispose(): void};
type Runtime = Instance & {detachFromCurrentScope<T extends Owned>(value: T): T};
type Sources = Parameters<typeof runE4BV1Layer>[0]['sources'];
type Base = Sources['base'] & {
  readEmbeddingRows(ids: readonly number[], layer?: number, signal?: AbortSignal | null): Promise<Float32Array>;
};
type Manifest = Readonly<{bytes: Uint8Array; sha256: string; irSha256: string}>;
type LayerManifests = Readonly<{project: Manifest; tail: Manifest; perLayer: Manifest}>;
type Question = Parameters<Gemma4V1E4BOwnedRunner['run']>[1][number];
type Inputs = Readonly<{
  runtime: Runtime;
  device: DLDevice;
  vm: VirtualMachine;
  sources: Omit<Sources, 'base'> & {base: Base};
  layers: readonly LayerManifests[];
  norm: Manifest;
  head: Manifest;
  releaseCachedMemory(): Promise<void> | void;
  dispose(): Promise<void> | void;
}>;
type Cache = {key: Owned; value: Owned};
type LayerCall = Parameters<typeof runE4BV1Decoder<Owned>>[1];

function disposeCaches(caches: readonly Cache[]) {
  let first: unknown;
  let failed = false;
  for (const {key, value} of caches)
    for (const tensor of [key, value]) {
      try {
        tensor.dispose();
      } catch (error) {
        if (!failed) {
          failed = true;
          first = error;
        }
      }
    }
  if (failed) throw first;
}

function stage<T>(
  deps: Inputs,
  manifest: Manifest,
  name: 'per_layer' | 'norm' | 'head',
  values: Tensor[],
  signal: AbortSignal,
  useResult: (value: unknown) => Promise<T>
) {
  return withE4BStage({
    runtime: deps.runtime,
    device: deps.device,
    vm: deps.vm,
    entry: `${name}_main`,
    inputs: values,
    description: manifest.bytes,
    descriptionSha: manifest.sha256,
    stage: name,
    irSha: manifest.irSha256,
    sources: deps.sources,
    signal,
    useResult
  });
}

async function scoped<T>(deps: Inputs, action: () => Promise<T>): Promise<T> {
  deps.runtime.beginScope();
  return withGemma4V2Cleanup(action, () => deps.runtime.endScope());
}

async function segment<T>(
  deps: Inputs,
  ids: readonly number[],
  offset: number,
  signal: AbortSignal,
  use: (hidden: Owned, layer: LayerCall) => Promise<T>
): Promise<T> {
  return scoped(deps, async () => {
    signal.throwIfAborted();
    const {runtime, device, vm} = deps,
      count = ids.length;
    if (!count || offset < 0 || !Number.isSafeInteger(offset) || offset + count > 0x7fffffff)
      throw new Error('Invalid E4B segment positions.');
    const rows = await deps.sources.base.readEmbeddingRows(ids, undefined, signal);
    const input = runtime.empty([1, count, 2560], 'float32', device).copyFrom(rows);
    const hidden = vm.getFunction('word_main')(input) as Owned;
    const positions = runtime
      .empty([1, count], 'int32', device)
      .copyFrom(Int32Array.from({length: count}, (_, index) => offset + index));
    const rope = (name: string) => vm.getFunction(`rotary_${name}_main`)(positions) as {get(index: number): Tensor};
    const sliding = rope('sliding'),
      full = rope('full');
    const run: LayerCall = async (layerInput) => {
      const index = layerInput.index,
        manifest = deps.layers[index];
      if (!manifest) throw new Error('Missing E4B layer binding.');
      const identity = await deps.sources.base.readEmbeddingRows(ids, index, signal);
      const selected = runtime.empty([1, count, 256], 'float32', device).copyFrom(identity);
      const pair = index % 6 === 5 ? full : sliding;
      return withGemma4V2Cleanup(
        () =>
          stage(deps, manifest.perLayer, 'per_layer', [hidden, selected], signal, async (value) =>
            runE4BV1Layer(deps, {
              ...layerInput,
              perLayer: value as Tensor,
              cosine: pair.get(0),
              sine: pair.get(1),
              project: manifest.project,
              tail: manifest.tail,
              signal
            })
          ),
        () => (selected as Owned).dispose()
      );
    };
    return use(hidden, run);
  });
}

async function score(
  deps: Inputs,
  hidden: Owned,
  answer: number,
  options: readonly number[],
  signal: AbortSignal
): Promise<Float32Array> {
  const {runtime, device} = deps,
    length = hidden.shape[1]!;
  if (
    !Number.isInteger(answer) ||
    answer < 0 ||
    answer >= length ||
    !options.length ||
    options.some((index) => !Number.isInteger(index) || index < 0 || index >= length)
  )
    throw new Error('Invalid E4B pointer indices.');
  return stage(deps, deps.norm, 'norm', [hidden], signal, async (value) => {
    const host = runtime.empty([1, length, 2560], 'float32', runtime.cpu()).copyFrom(value as Tensor);
    await device.sync();
    signal.throwIfAborted();
    const all = host.toArray();
    if (!(all instanceof Float32Array) || all.length !== length * 2560)
      throw new Error('Invalid E4B normalized output.');
    const query = runtime.empty([1, 2560], 'float32', device).copyFrom(all.slice(answer * 2560, (answer + 1) * 2560));
    const selected = new Float32Array(options.length * 2560);
    for (const [index, position] of options.entries())
      selected.set(all.subarray(position * 2560, (position + 1) * 2560), index * 2560);
    const keys = runtime.empty([1, options.length, 2560], 'float32', device).copyFrom(selected);
    return stage(deps, deps.head, 'head', [query, keys], signal, async (result) => {
      const output = runtime.empty([1, options.length], 'float32', runtime.cpu()).copyFrom(result as Tensor);
      await device.sync();
      signal.throwIfAborted();
      const logits = output.toArray();
      if (
        !(logits instanceof Float32Array) ||
        logits.length !== options.length ||
        !logits.every((value) => Number.isFinite(value) || value === -Infinity)
      )
        throw new Error('Invalid E4B pointer output.');
      return logits.slice();
    });
  });
}

async function question(
  deps: Inputs,
  state: readonly number[],
  item: Question,
  prefix: readonly Cache[] | undefined,
  signal: AbortSignal
) {
  const cached = prefix !== undefined,
    ids = cached ? item.ids : [...state, ...item.ids],
    base = cached ? 0 : state.length;
  return segment(deps, ids, cached ? state.length : 0, signal, async (hidden, run) => {
    const output = await runE4BV1Decoder(hidden, run, signal, prefix);
    return withGemma4V2Cleanup(
      () =>
        score(
          deps,
          output,
          base + item.answerIndex,
          item.optionIndices.map((index) => base + index),
          signal
        ),
      () => output.dispose()
    );
  });
}

export function createE4BV1OwnedRunner(deps: Inputs): Gemma4V1E4BOwnedRunner {
  if (deps.layers.length !== 42) throw new Error('E4B requires 42 graph bindings.');
  return {
    supportsPrefixReuse: true,
    async run(state, questions, signal, usePrefixCache = true) {
      signal.throwIfAborted();
      let prefix: readonly Cache[] | undefined;
      if (usePrefixCache && questions.length > 1 && state.length) {
        let captured: readonly Cache[] | undefined;
        try {
          prefix = await segment(deps, state, 0, signal, async (hidden, run) => {
            captured = await runE4BV1Prefix(hidden, run, signal);
            return captured;
          });
        } catch (error) {
          if (captured) {
            try {
              disposeCaches(captured);
            } catch {
              /* Preserve the original prefill or scope failure. */
            }
          }
          throw error;
        }
      }
      return withGemma4V2Cleanup(
        async () => {
          const results: Float32Array[] = [];
          for (const item of questions) {
            signal.throwIfAborted();
            results.push(await question(deps, state, item, prefix, signal));
          }
          return results;
        },
        () => {
          if (prefix) disposeCaches(prefix);
        }
      );
    },
    releaseCachedMemory: deps.releaseCachedMemory,
    dispose: deps.dispose
  };
}

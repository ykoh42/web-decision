// Internal orchestration for the pinned E4B v1 42-layer topology.
export interface E4BOwnedTensor {
  dispose(): void;
}
type Family = 'sliding' | 'full';
type Shared<T> = Readonly<{key: T; value: T}>;
type LayerResult<T> = Readonly<{hidden: T; shared?: Shared<T>}>;
type LayerInput<T> = Readonly<{
  index: number;
  family: Family;
  hidden: T;
  shared?: Shared<T>;
  prefix?: Shared<T>;
  captureKeyValues?: boolean;
  retainShared: boolean;
  signal?: AbortSignal | null;
}>;

function disposeAll<T extends E4BOwnedTensor>(values: readonly T[]) {
  let failure: unknown;
  let failed = false;
  for (const value of new Set(values)) {
    try {
      value.dispose();
    } catch (error) {
      if (!failed) {
        failure = error;
        failed = true;
      }
    }
  }
  if (failed) throw failure;
}

function disposeQuietly<T extends E4BOwnedTensor>(values: readonly T[]) {
  try {
    disposeAll(values);
  } catch {
    /* Preserve the earlier error. */
  }
}

class DecoderState<T extends E4BOwnedTensor> {
  hidden: T;
  ownsHidden = false;
  readonly shared = new Map<Family, Shared<T>>();
  constructor(readonly initial: T) {
    this.hidden = initial;
  }
  resources(): T[] {
    return [...this.shared.values()].flatMap(({key, value}) => [key, value]);
  }

  input(index: number, signal?: AbortSignal | null): LayerInput<T> {
    const family: Family = index % 6 === 5 ? 'full' : 'sliding';
    const cache = index >= 24 ? this.shared.get(family) : undefined;
    if (index >= 24 && !cache) throw new Error('Missing E4B shared KV producer.');
    return {
      index,
      family,
      hidden: this.hidden,
      ...(cache ? {shared: cache} : {}),
      retainShared: index === 22 || index === 23,
      ...(signal ? {signal} : {})
    };
  }

  accept(input: LayerInput<T>, result: LayerResult<T>) {
    const returned = [result.hidden, ...(result.shared ? [result.shared.key, result.shared.value] : [])];
    const held = this.resources();
    if (
      returned.some((value) => value === this.initial || value === this.hidden || held.includes(value)) ||
      new Set(returned).size !== returned.length ||
      Boolean(result.shared) !== input.retainShared
    ) {
      disposeQuietly(
        returned.filter((value) => value !== this.initial && value !== this.hidden && !held.includes(value))
      );
      throw new Error('Invalid E4B layer tensor ownership.');
    }
    const previous = this.hidden;
    const disposePrevious = this.ownsHidden;
    this.hidden = result.hidden;
    this.ownsHidden = true;
    if (result.shared) this.shared.set(input.family, result.shared);
    if (disposePrevious) previous.dispose();
  }

  abort() {
    disposeQuietly([...this.resources(), ...(this.ownsHidden ? [this.hidden] : [])]);
  }
  finish(): T {
    try {
      disposeAll(this.resources());
    } catch (error) {
      if (this.ownsHidden) disposeQuietly([this.hidden]);
      throw error;
    }
    return this.hidden;
  }
}

/**
 * `initial` is borrowed. Each `runLayer` result transfers newly owned tensors.
 * On failure, `runLayer` must clean any allocations it did not return.
 */
export async function runE4BV1Decoder<T extends E4BOwnedTensor>(
  initial: T,
  runLayer: (input: LayerInput<T>) => Promise<LayerResult<T>>,
  signal?: AbortSignal | null,
  prefix?: readonly Shared<T>[]
): Promise<T> {
  if (prefix && (prefix.length !== 24 || new Set(prefix.flatMap(({key, value}) => [key, value])).size !== 48))
    throw new Error('Invalid E4B prefix cache.');
  const state = new DecoderState(initial);
  try {
    for (let index = 0; index < 42; index++) {
      signal?.throwIfAborted();
      const original = state.input(index, signal);
      const input = prefix && index < 24 ? {...original, prefix: prefix[index]!} : original;
      const result = await runLayer(input);
      if (prefix) {
        const borrowed = prefix.flatMap(({key, value}) => [key, value]);
        const returned = [result.hidden, ...(result.shared ? [result.shared.key, result.shared.value] : [])];
        if (returned.some((value) => borrowed.includes(value))) {
          const held = state.resources();
          disposeQuietly(
            returned.filter(
              (value) =>
                value !== initial && value !== state.hidden && !held.includes(value) && !borrowed.includes(value)
            )
          );
          throw new Error('E4B layer returned a borrowed prefix tensor.');
        }
      }
      state.accept(input, result);
    }
    signal?.throwIfAborted();
  } catch (error) {
    state.abort();
    throw error;
  }
  return state.finish();
}

/** Retain the first 24 causal KV states; caller owns the returned tensors. */
export async function runE4BV1Prefix<T extends E4BOwnedTensor>(
  initial: T,
  runLayer: (input: LayerInput<T>) => Promise<LayerResult<T>>,
  signal?: AbortSignal | null
): Promise<readonly Shared<T>[]> {
  let hidden = initial;
  const caches: Shared<T>[] = [];
  try {
    for (let index = 0; index < 24; index++) {
      signal?.throwIfAborted();
      const family: Family = index % 6 === 5 ? 'full' : 'sliding';
      const result = await runLayer({
        index,
        family,
        hidden,
        retainShared: index === 22 || index === 23,
        captureKeyValues: true,
        ...(signal ? {signal} : {})
      });
      const held = caches.flatMap(({key, value}) => [key, value]);
      const returned = [result.hidden, ...(result.shared ? [result.shared.key, result.shared.value] : [])];
      if (
        !result.shared ||
        returned.some((value) => value === initial || value === hidden || held.includes(value)) ||
        new Set(returned).size !== returned.length
      ) {
        disposeQuietly(returned.filter((value) => value !== initial && value !== hidden && !held.includes(value)));
        throw new Error('Invalid E4B prefix tensor ownership.');
      }
      const previous = hidden;
      hidden = result.hidden;
      caches.push(result.shared);
      if (previous !== initial) previous.dispose();
    }
    signal?.throwIfAborted();
    if (hidden !== initial) {
      const last = hidden;
      hidden = initial;
      last.dispose();
    }
    return caches;
  } catch (error) {
    disposeQuietly([...caches.flatMap(({key, value}) => [key, value]), ...(hidden !== initial ? [hidden] : [])]);
    throw error;
  }
}

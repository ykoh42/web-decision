import {WebDecisionError} from '../kev.js';
import type {Gemma4V1E4BOwnedRunner} from './gemma4-v1-e4b-session.mjs';

/** Release the owned TVM instance and device, recreating them for the next request. */
export function createResettableE4BRunner(
  initial: Gemma4V1E4BOwnedRunner,
  create: (signal: AbortSignal) => Promise<Gemma4V1E4BOwnedRunner>
): Gemma4V1E4BOwnedRunner {
  let current: Gemma4V1E4BOwnedRunner | undefined = initial;
  let closed = false;

  async function discard() {
    const previous = current;
    current = undefined;
    if (previous) await previous.dispose();
  }

  return {
    supportsPrefixReuse: initial.supportsPrefixReuse,
    async run(state, questions, signal, usePrefixCache) {
      if (closed) throw new WebDecisionError('SESSION_CLOSED', 'The E4B runner is closed.');
      signal.throwIfAborted();
      const active = current ?? (current = await create(signal));
      return active.run(state, questions, signal, usePrefixCache);
    },
    async releaseCachedMemory() {
      if (closed) throw new WebDecisionError('SESSION_CLOSED', 'The E4B runner is closed.');
      await discard();
    },
    async dispose() {
      if (closed) return;
      closed = true;
      await discard();
    }
  };
}

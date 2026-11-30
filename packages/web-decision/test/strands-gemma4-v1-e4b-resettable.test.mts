import assert from 'node:assert/strict';
import test from 'node:test';
import {createResettableE4BRunner} from '../src/strands/gemma4-v1-e4b-resettable.mjs';
import type {Gemma4V1E4BOwnedRunner} from '../src/strands/gemma4-v1-e4b-session.mjs';

function fakeRunner(value: number) {
  let disposals = 0;
  const runner: Gemma4V1E4BOwnedRunner = {
    supportsPrefixReuse: true,
    async run() {
      return [Float32Array.of(value)];
    },
    releaseCachedMemory() {
      throw new Error('Expected complete runtime disposal.');
    },
    dispose() {
      disposals++;
    }
  };
  return {
    runner,
    get disposals() {
      return disposals;
    }
  };
}

test('releases the whole TVM runtime once and recreates it only for the next request', async () => {
  const first = fakeRunner(1),
    second = fakeRunner(2);
  let creations = 0;
  const owned = createResettableE4BRunner(first.runner, async () => {
    creations++;
    return second.runner;
  });
  const signal = new AbortController().signal;
  assert.equal((await owned.run([], [], signal))[0]?.[0], 1);
  await owned.releaseCachedMemory();
  await owned.releaseCachedMemory();
  assert.equal(first.disposals, 1);
  assert.equal(creations, 0);
  assert.equal((await owned.run([], [], signal))[0]?.[0], 2);
  assert.equal(creations, 1);
  await owned.dispose();
  await owned.dispose();
  assert.equal(second.disposals, 1);
  await assert.rejects(owned.run([], [], signal), {code: 'SESSION_CLOSED'});
});

test('failed recreation leaves the session retryable and aborted requests do not create a device', async () => {
  const first = fakeRunner(1),
    replacement = fakeRunner(2);
  let creations = 0;
  const owned = createResettableE4BRunner(first.runner, async () => {
    creations++;
    if (creations === 1) throw new Error('device unavailable');
    return replacement.runner;
  });
  await owned.releaseCachedMemory();
  const aborted = AbortSignal.abort(new Error('cancelled'));
  await assert.rejects(owned.run([], [], aborted), /cancelled/u);
  assert.equal(creations, 0);
  const signal = new AbortController().signal;
  await assert.rejects(owned.run([], [], signal), /device unavailable/u);
  assert.equal((await owned.run([], [], signal))[0]?.[0], 2);
  assert.equal(creations, 2);
  await owned.dispose();
  assert.equal(replacement.disposals, 1);
});

test('session waits for an active inference before resetting the runtime', async () => {
  const {createGemma4V1E4BSession} = await import('../src/strands/gemma4-v1-e4b-session.mjs');
  let start!: () => void;
  let finish!: () => void;
  const started = new Promise<void>((resolve) => {
    start = resolve;
  });
  const finished = new Promise<void>((resolve) => {
    finish = resolve;
  });
  let disposed = 0;
  const first: Gemma4V1E4BOwnedRunner = {
    supportsPrefixReuse: true,
    async run(_state, questions) {
      start();
      await finished;
      return questions.map(() => [0, 1]);
    },
    releaseCachedMemory() {},
    dispose() {
      disposed++;
    }
  };
  const replacement: Gemma4V1E4BOwnedRunner = {
    supportsPrefixReuse: true,
    async run(_state, questions) {
      return questions.map(() => [0, 1]);
    },
    releaseCachedMemory() {},
    dispose() {}
  };
  const runner = createResettableE4BRunner(first, async () => replacement);
  const tokenizer = {
    encode: (text: string) => ({ids: Array.from(text, (character) => character.codePointAt(0)!)}),
    decode: (ids: number[]) => String.fromCodePoint(...ids)
  };
  const session = createGemma4V1E4BSession(tokenizer, runner);
  const request = {state: 'example', questions: {q: {instructions: 'confirm'}}};
  const inference = session.systemOne(request);
  await started;
  const release = session.releaseCachedMemory();
  assert.equal(disposed, 0);
  finish();
  await inference;
  await release;
  assert.equal(disposed, 1);
  assert.equal((await session.systemOne(request)).answers.q?.type, 'noul');
  await session.dispose();
});

test('a failed cleanup is reported and the old runtime is never reused', async () => {
  let disposals = 0;
  const replacement = fakeRunner(2);
  const first: Gemma4V1E4BOwnedRunner = {
    supportsPrefixReuse: true,
    async run() {
      return [Float32Array.of(1)];
    },
    releaseCachedMemory() {},
    dispose() {
      disposals++;
      throw new Error('cleanup failed');
    }
  };
  const runner = createResettableE4BRunner(first, async () => replacement.runner);
  await assert.rejects(async () => runner.releaseCachedMemory(), /cleanup failed/u);
  assert.equal((await runner.run([], [], new AbortController().signal))[0]?.[0], 2);
  await runner.dispose();
  assert.equal(disposals, 1);
  assert.equal(replacement.disposals, 1);
});

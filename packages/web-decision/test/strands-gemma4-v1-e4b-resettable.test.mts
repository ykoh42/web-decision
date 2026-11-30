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

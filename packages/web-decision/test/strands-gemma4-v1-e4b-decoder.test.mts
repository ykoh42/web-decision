import assert from 'node:assert/strict';
import test from 'node:test';
import {runE4BV1Decoder, runE4BV1Prefix} from '../src/strands/gemma4-v1-e4b-decoder.mjs';

class Owned {
  disposed = 0;
  constructor(readonly name: string) {}
  dispose() {
    this.disposed++;
  }
}

test('prefix captures 24 layers and both suffixes borrow the same exact KV cache', async () => {
  const state = new Owned('state');
  const prefill = await runE4BV1Prefix(state, async ({index, captureKeyValues}) => {
    assert.equal(captureKeyValues, true);
    return {
      hidden: new Owned(`prefix-hidden-${index}`),
      shared: {key: new Owned(`key-${index}`), value: new Owned(`value-${index}`)}
    };
  });
  assert.equal(prefill.length, 24);
  for (let question = 0; question < 2; question++) {
    const initial = new Owned(`question-${question}`);
    const output = await runE4BV1Decoder(
      initial,
      async ({index, prefix, retainShared}) => {
        assert.equal(prefix, index < 24 ? prefill[index] : undefined);
        const hidden = new Owned(`answer-${question}-${index}`);
        return retainShared
          ? {hidden, shared: {key: new Owned('shared-key'), value: new Owned('shared-value')}}
          : {hidden};
      },
      undefined,
      prefill
    );
    output.dispose();
  }
  assert.ok(prefill.every(({key, value}) => key.disposed === 0 && value.disposed === 0));
  for (const {key, value} of prefill) {
    key.dispose();
    value.dispose();
  }
  assert.equal(state.disposed, 0);
});

test('failed prefix prefill releases every captured key and value without disposing the input', async () => {
  const state = new Owned('state'),
    made: Owned[] = [],
    failure = new Error('lost device');
  await assert.rejects(
    runE4BV1Prefix(state, async ({index}) => {
      if (index === 5) throw failure;
      const hidden = new Owned(`hidden-${index}`),
        key = new Owned(`key-${index}`),
        value = new Owned(`value-${index}`);
      made.push(hidden, key, value);
      return {hidden, shared: {key, value}};
    }),
    (error) => error === failure
  );
  assert.ok(made.every((item) => item.disposed === 1));
  assert.equal(state.disposed, 0);
});

test('42 layers retain exactly the two original KV producers and free intermediate tensors', async () => {
  const initial = new Owned('borrowed');
  const outputs: Owned[] = [];
  const caches = new Map<string, {key: Owned; value: Owned}>();
  const result = await runE4BV1Decoder(initial, async ({index, family, retainShared, shared}) => {
    assert.equal(family, index % 6 === 5 ? 'full' : 'sliding');
    if (index >= 24) assert.equal(shared, caches.get(family));
    else assert.equal(shared, undefined);
    const hidden = new Owned(`hidden-${index}`);
    outputs.push(hidden);
    if (!retainShared) return {hidden};
    assert.ok(index === 22 || index === 23);
    const stored = {key: new Owned(`${family}-key`), value: new Owned(`${family}-value`)};
    caches.set(family, stored);
    return {hidden, shared: stored};
  });
  assert.equal(result, outputs[41]);
  assert.equal(initial.disposed, 0);
  assert.ok(outputs.slice(0, -1).every((item) => item.disposed === 1));
  assert.equal(result.disposed, 0);
  assert.ok([...caches.values()].every(({key, value}) => key.disposed === 1 && value.disposed === 1));
  result.dispose();
});

test('abort disposes both shared caches and current output without changing the reason', async () => {
  const initial = new Owned('borrowed');
  const made: Owned[] = [];
  const controller = new AbortController();
  const reason = new Error('user cancelled');
  await assert.rejects(
    runE4BV1Decoder(
      initial,
      async ({index, retainShared}) => {
        const hidden = new Owned(`hidden-${index}`);
        made.push(hidden);
        if (index === 25) controller.abort(reason);
        if (!retainShared) return {hidden};
        const key = new Owned(`key-${index}`),
          value = new Owned(`value-${index}`);
        made.push(key, value);
        return {hidden, shared: {key, value}};
      },
      controller.signal
    ),
    (error) => error === reason
  );
  assert.equal(initial.disposed, 0);
  assert.ok(made.every((value) => value.disposed === 1));
});

test('malformed layer ownership frees newly returned tensors and preserves the borrowed input', async () => {
  const initial = new Owned('borrowed');
  const unexpected = new Owned('unexpected');
  await assert.rejects(
    runE4BV1Decoder(initial, async () => ({hidden: unexpected, shared: {key: unexpected, value: initial}})),
    /ownership/u
  );
  assert.equal(unexpected.disposed, 1);
  assert.equal(initial.disposed, 0);
});

test('cleanup failure still frees the completed output and every other cache', async () => {
  const initial = new Owned('borrowed');
  const made: Owned[] = [];
  const cleanupError = new Error('cleanup failed');
  await assert.rejects(
    runE4BV1Decoder(initial, async ({index, retainShared}) => {
      const hidden = new Owned(`hidden-${index}`);
      made.push(hidden);
      if (!retainShared) return {hidden};
      const key = new Owned(`key-${index}`),
        value = new Owned(`value-${index}`);
      made.push(key, value);
      if (index === 22)
        key.dispose = () => {
          key.disposed++;
          throw cleanupError;
        };
      return {hidden, shared: {key, value}};
    }),
    (error) => error === cleanupError
  );
  assert.ok(made.every((value) => value.disposed === 1));
  assert.equal(initial.disposed, 0);
});

test('a failed intermediate disposal still cleans the next layer output', async () => {
  const initial = new Owned('borrowed');
  const made: Owned[] = [];
  const cleanupError = new Error('intermediate cleanup failed');
  await assert.rejects(
    runE4BV1Decoder(initial, async ({index}) => {
      const hidden = new Owned(`hidden-${index}`);
      made.push(hidden);
      if (index === 0)
        hidden.dispose = () => {
          hidden.disposed++;
          throw cleanupError;
        };
      return {hidden};
    }),
    (error) => error === cleanupError
  );
  assert.equal(initial.disposed, 0);
  assert.equal(made.length, 2);
  assert.ok(made.every((value) => value.disposed === 1));
});

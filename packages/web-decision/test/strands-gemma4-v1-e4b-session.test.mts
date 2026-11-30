import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createGemma4V1E4BSession,
  STRANDS_GEMMA4_V1_E4B_MODEL,
  type Gemma4V1E4BOwnedRunner
} from '../src/strands/gemma4-v1-e4b-session.mjs';

const tokenizer = {
  encode: (text: string, {add_special_tokens}: {add_special_tokens: boolean}) => ({
    ids: [...(add_special_tokens ? [2] : []), ...Array.from(text, (char) => char.codePointAt(0)!)]
  }),
  decode: (ids: number[]) => String.fromCodePoint(...ids)
};

const request = {
  state: 'The customer was charged twice for one order.',
  questions: {
    route: {
      instructions: 'Which team should review this?',
      criteria: {billing: 'Payment issues', support: 'Other issues'}
    },
    duplicate: {instructions: 'Was the customer charged twice?'},
    severity: {instructions: 'How severe is this issue?', criteria: ['low', 'medium', 'high']}
  }
};

// Raw BF16 reference outputs from the pinned E4B checkpoint, prior to temperature.
const logits = [
  [1.3569029569625854, -1.3419954776763916],
  [-1.5758934020996094, 1.538999319076538],
  [-1.0852431058883667, -0.22979244589805603, 0.479071706533432]
];

const answers = {
  route: {
    type: 'choice',
    choice: 'billing',
    probabilities: {billing: 0.9702, support: 0.0298},
    confidence: 0.9404
  },
  duplicate: {type: 'noul', noul: 0.9948},
  severity: {
    type: 'score',
    score: 1.522,
    legend: {'0': 'low', '1': 'medium', '2': 'high'},
    probabilities: {'0': 0.1018, '1': 0.2744, '2': 0.6238},
    confidence: 0.478
  }
};

type SessionOptions = Parameters<typeof createGemma4V1E4BSession>[2];

function replay(supportsPrefixReuse: boolean) {
  let next = 0;
  let independentInputTokens = 0;
  let stateLength = 0;
  const batches: number[] = [];
  const prefixOptions: (boolean | undefined)[] = [];
  const runner: Gemma4V1E4BOwnedRunner = {
    supportsPrefixReuse,
    async run(state, questions, signal, usePrefixCache) {
      signal.throwIfAborted();
      stateLength = state.length;
      assert.equal(state[0], 2);
      batches.push(questions.length);
      prefixOptions.push(usePrefixCache);
      return questions.map((question) => {
        const expected = logits[next++]!;
        assert.equal(question.optionIndices.length, expected.length);
        assert.ok(question.optionIndices.every((index) => index < question.answerIndex));
        assert.equal(question.answerIndex, question.ids.length - 1);
        independentInputTokens += state.length + question.ids.length;
        return expected;
      });
    },
    releaseCachedMemory() {},
    dispose() {}
  };
  return {
    runner,
    batches,
    prefixOptions,
    stateLength: () => stateLength,
    independentUsage: () => independentInputTokens
  };
}

async function checkPolicy(
  options: SessionOptions,
  expectedBatches: number[],
  prefills: number,
  supportsPrefixReuse = true
) {
  const run = replay(supportsPrefixReuse);
  const session = createGemma4V1E4BSession(tokenizer, run.runner, options);
  try {
    const response = await session.systemOne(request);
    assert.deepEqual(run.batches, expectedBatches);
    assert.deepEqual(
      run.prefixOptions,
      expectedBatches.map(() => (options?.usePrefixCache ?? true) && supportsPrefixReuse)
    );
    assert.deepEqual(Object.keys(response.answers), ['route', 'duplicate', 'severity']);
    assert.deepEqual(response, {
      model: STRANDS_GEMMA4_V1_E4B_MODEL,
      answers,
      usage: {
        input_tokens: run.independentUsage() - (3 - prefills) * run.stateLength(),
        output_tokens: 3
      }
    });
  } finally {
    await session.dispose();
  }
}

test('E4B v1 preserves numeric-looking question and option key order in its response', async () => {
  const session = createGemma4V1E4BSession(tokenizer, {
    supportsPrefixReuse: true,
    async run(_state, questions) {
      return questions.map(() => [0, 0]);
    },
    releaseCachedMemory() {},
    dispose() {}
  });
  try {
    const result = await session.systemOne({
      state: '',
      questions: new Map([
        [
          '10',
          {
            type: 'choice',
            instructions: 'Pick',
            criteria: new Map([
              ['10', null],
              ['2', null]
            ])
          }
        ],
        ['2', {type: 'noul', instructions: 'Check'}]
      ])
    });
    assert.deepEqual(Object.keys(result.answers), ['10', '2']);
    const answer = result.answers['10'];
    assert.equal(answer?.type, 'choice');
    if (answer?.type !== 'choice') throw new Error('Expected choice answer.');
    assert.deepEqual(Object.keys(answer.probabilities), ['10', '2']);
    assert.equal(answer.choice, '10');
    assert.ok(JSON.stringify(result.answers).startsWith('{"10":{"type":"choice","choice":"10","probabilities":{"10":'));
  } finally {
    await session.dispose();
  }
});

test('E4B v1 infers all question types and uses its own calibration with the default prefix', async () => {
  await checkPolicy(undefined, [3], 1);
});

test('E4B v1 batches by question count and padded token budget with upstream usage', async () => {
  await checkPolicy({maxBatch: 2}, [2, 1], 2);
  await checkPolicy({maxBatchTokens: 1}, [1, 1, 1], 3);
  await checkPolicy({usePrefixCache: false}, [3], 3);
});

test('E4B v1 counts repeated state tokens when the decoder runs each question in full', async () => {
  await checkPolicy(undefined, [3], 3, false);
});

test('E4B v1 applies choice, score, context and text-only boundaries before inference', async () => {
  const calls: number[] = [];
  const session = createGemma4V1E4BSession(tokenizer, {
    supportsPrefixReuse: false,
    async run(state, questions) {
      calls.push(state.length + questions[0]!.ids.length);
      return questions.map((question) => new Float32Array(question.optionIndices.length));
    },
    releaseCachedMemory() {},
    dispose() {}
  });
  const input = (state: string, criteria?: unknown) => ({state, questions: {q: {instructions: 'Check', criteria}}});
  const options = (count: number) =>
    Object.fromEntries(Array.from({length: count}, (_, index) => [`option-${index}`, null]));
  try {
    const overhead = (await session.systemOne(input(''))).usage.input_tokens;
    assert.equal((await session.systemOne(input('x'.repeat(4096 - overhead)))).usage.input_tokens, 4096);
    await assert.rejects(session.systemOne(input('x'.repeat(4097 - overhead))), /4096-token context/);
    assert.equal((await session.systemOne(input('', options(255)))).answers.q?.type, 'choice');
    await assert.rejects(session.systemOne(input('', options(256))), /at most 255/);
    assert.equal((await session.systemOne(input('', Array(10).fill('level')))).answers.q?.type, 'score');
    await assert.rejects(session.systemOne(input('', Array(11).fill('level'))), /2 to 10 levels/);
    const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a/vsAAAAASUVORK5CYII=';
    await assert.rejects(
      session.systemOne({...input(''), images: [`data:image/png;base64,${png}`]}),
      /text state only/
    );
    assert.equal(calls.length, 4);
  } finally {
    await session.dispose();
  }
});

test('E4B v1 accepts an explicit evaluation window and refuses input beyond it', async () => {
  const session = createGemma4V1E4BSession(
    tokenizer,
    {
      supportsPrefixReuse: false,
      async run(_state, questions) {
        return questions.map(() => [0, 1]);
      },
      releaseCachedMemory() {},
      dispose() {}
    },
    {maxLength: 32768}
  );
  const request = (length: number) => ({state: 'x'.repeat(length), questions: {q: {instructions: 'Check'}}});
  try {
    const overhead = (await session.systemOne(request(0))).usage.input_tokens;
    assert.equal((await session.systemOne(request(32768 - overhead))).usage.input_tokens, 32768);
    await assert.rejects(session.systemOne(request(32769 - overhead)), /32768-token context/);
  } finally {
    await session.dispose();
  }
});

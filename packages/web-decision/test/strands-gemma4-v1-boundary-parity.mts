// Run with: node --import tsx test/strands-gemma4-v1-boundary-parity.mts CHECKPOINT UPSTREAM PYTHON
import {Tokenizer} from '@huggingface/tokenizers';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createGemma4V1E4BSession} from '../src/strands/gemma4-v1-e4b-session.mjs';

const revision = 'c3c845782095b31d438963ac2afcdfe41b49f757';
const pins = {
  'tokenizer.json': '30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd',
  'tokenizer_config.json': '3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999'
};
const [checkpointArg, upstreamArg, python] = process.argv.slice(2);
if (!checkpointArg || !upstreamArg || !python || process.argv.length !== 5)
  throw new Error('Provide checkpoint directory, upstream checkout, and Python executable.');
const checkpoint = resolve(checkpointArg),
  upstream = resolve(upstreamArg);
const git = (...args: string[]) => execFileSync('git', ['-C', upstream, ...args], {encoding: 'utf8'}).trim();
assert.equal(git('rev-parse', 'HEAD'), revision, 'Unexpected upstream revision.');
assert.equal(git('status', '--porcelain'), '', 'Upstream checkout must be clean.');
const data = Object.fromEntries(
  Object.entries(pins).map(([name, digest]) => {
    const bytes = readFileSync(join(checkpoint, name));
    assert.equal(createHash('sha256').update(bytes).digest('hex'), digest, `Unexpected ${name}.`);
    return [name, JSON.parse(bytes.toString('utf8'))];
  })
);
const tokenizer = new Tokenizer(data['tokenizer.json'], data['tokenizer_config.json']);
type Question = {ids: readonly number[]; optionIndices: readonly number[]; answerIndex: number};
type Call = {state: readonly number[]; questions: readonly Question[]; shared: boolean};
type Reference = {calls: Call[]; response: unknown};
const referencePath = fileURLToPath(
  new URL('../../../scripts/strands/gemma4_v1_e4b/boundary_parity_reference.py', import.meta.url)
);
const reference = JSON.parse(
  execFileSync(python, [referencePath, checkpoint], {
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
    env: {...process.env, PYTHONPATH: join(upstream, 'src'), PYTHONDONTWRITEBYTECODE: '1', OMP_NUM_THREADS: '2'}
  })
) as {
  batch: Record<string, Reference>;
  choice255: Reference;
  choice256Rejected: boolean;
  boundaries: Record<string, {state: string; accepted: boolean; calls?: Call[]; response?: unknown}>;
};

async function evaluate(
  request: unknown,
  options: {maxBatchTokens?: number; usePrefixCache?: boolean; maxLength?: number} = {}
) {
  const calls: Call[] = [];
  const session = createGemma4V1E4BSession(
    tokenizer,
    {
      supportsPrefixReuse: true,
      async run(state, questions, _signal, usePrefixCache) {
        calls.push({state, questions, shared: Boolean(usePrefixCache && questions.length > 1)});
        return questions.map((question) => new Float32Array(question.optionIndices.length));
      },
      releaseCachedMemory() {},
      dispose() {}
    },
    options
  );
  try {
    return {calls, response: await session.systemOne(request)};
  } finally {
    await session.dispose();
  }
}

const questions = Object.fromEntries(
  Array.from({length: 33}, (_, i) => [
    `question-${i}`,
    {type: 'noul', instructions: `Check ${i}: ${'more '.repeat(i % 7)}`}
  ])
);
for (const budget of [0, 300]) {
  for (const prefix of [true, false]) {
    const actual = await evaluate(
      {state: 'A customer asks a question.', questions},
      {maxBatchTokens: budget, usePrefixCache: prefix}
    );
    assert.deepEqual(
      actual,
      reference.batch[`${budget}:${Number(prefix)}`],
      `33-question budget ${budget} prefix ${prefix}`
    );
  }
}
const criteria = Object.fromEntries(Array.from({length: 255}, (_, index) => [`option-${index}`, null]));
assert.deepEqual(
  await evaluate({state: '', questions: {q: {type: 'choice', instructions: 'Pick', criteria}}}),
  reference.choice255,
  '255-choice input and output'
);
assert.equal(reference.choice256Rejected, true);
await assert.rejects(
  evaluate({state: '', questions: {q: {type: 'choice', instructions: 'Pick', criteria: {...criteria, extra: null}}}}),
  /at most 255/
);
for (const [window, total] of [
  [4096, 4095],
  [4096, 4096],
  [4096, 4097],
  [32768, 32767],
  [32768, 32768],
  [32768, 32769]
] as const) {
  const expected = reference.boundaries[`${window}:${total}`]!;
  const request = {state: expected.state, questions: {q: {type: 'noul', instructions: 'Check'}}};
  if (!expected.accepted) {
    await assert.rejects(evaluate(request, {maxLength: window}), /context window/);
  } else {
    const actual = await evaluate(request, {maxLength: window});
    assert.deepEqual(actual, {calls: expected.calls, response: expected.response}, `${total}-token boundary`);
  }
}
console.log(
  JSON.stringify({
    upstream: revision,
    questionCount: 33,
    budgets: [0, 300],
    prefixCache: [true, false],
    choiceCounts: [255, 256],
    contexts: [4095, 4096, 4097, 32767, 32768, 32769],
    mismatches: 0
  })
);

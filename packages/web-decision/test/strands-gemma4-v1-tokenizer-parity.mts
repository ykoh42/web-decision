// Run with: node --import tsx test/strands-gemma4-v1-tokenizer-parity.mts CHECKPOINT UPSTREAM PYTHON
import {Tokenizer} from '@huggingface/tokenizers';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createGemma4V1E4BSession} from '../src/strands/gemma4-v1-e4b-session.mjs';
import {packPinnedStrandsGemma4V1Request} from '../src/strands/gemma4-protocol.mjs';

const revision = 'c3c845782095b31d438963ac2afcdfe41b49f757';
const pins = {
  'tokenizer.json': '30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd',
  'tokenizer_config.json': '3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999'
};
const fragments = [
  'A',
  '한글',
  '👨‍👩‍👦',
  'e\u0301',
  '\r',
  '\n',
  ' ',
  '  ',
  '\t',
  '<bos>',
  '\u200b',
  '\u0000',
  '\u0085',
  '🏳️‍🌈',
  '\ufffd',
  'ﬀ',
  '中',
  'é',
  'a',
  '[',
  ']',
  '</options>'
];

function cases() {
  let seed = 4729;
  const random = () => (seed = (seed * 16807) % 2147483647);
  return Array.from({length: 200}, () => {
    let text = '';
    for (let i = 0, n = 2 + (random() % 9); i < n; i++) text += fragments[random() % fragments.length];
    return text;
  });
}

const [checkpointArg, upstreamArg, python] = process.argv.slice(2);
if (!checkpointArg || !upstreamArg || !python || process.argv.length !== 5)
  throw new Error('Provide checkpoint directory, upstream checkout, and Python executable.');
const checkpoint = resolve(checkpointArg),
  upstream = resolve(upstreamArg);
const git = (...args: string[]) => execFileSync('git', ['-C', upstream, ...args], {encoding: 'utf8'}).trim();
assert.equal(git('rev-parse', 'HEAD'), revision, 'Unexpected upstream revision.');
assert.equal(git('status', '--porcelain'), '', 'Upstream checkout must be clean.');
const data = Object.fromEntries(
  Object.entries(pins).map(([name, sha]) => {
    const bytes = readFileSync(join(checkpoint, name));
    assert.equal(createHash('sha256').update(bytes).digest('hex'), sha, `Unexpected ${name}.`);
    return [name, JSON.parse(bytes.toString('utf8'))];
  })
);
const tokenizer = new Tokenizer(data['tokenizer.json'], data['tokenizer_config.json']);
const inputs = cases();
const reference = fileURLToPath(
  new URL('../../../scripts/strands/gemma4_v1_e4b/tokenizer_parity_reference.py', import.meta.url)
);
const result = JSON.parse(
  execFileSync(python, [reference, checkpoint], {
    input: JSON.stringify(inputs),
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
    env: {...process.env, PYTHONPATH: join(upstream, 'src'), PYTHONDONTWRITEBYTECODE: '1'}
  })
) as {
  tokenizersVersion: string;
  rows: {ids: number[]; options: number[]}[];
  orderedAnswers: Record<string, unknown>;
  answerKeys: string[];
  choiceKeys: string[];
};
assert.equal(result.rows.length, inputs.length);
for (const [index, text] of inputs.entries()) {
  const packed = packPinnedStrandsGemma4V1Request(tokenizer, {
    state: text,
    questions: {q: {type: 'choice', instructions: text, criteria: {first: text, second: 'other'}}}
  });
  assert.deepEqual(
    {ids: packed.rows[0]!.inputIds, options: packed.rows[0]!.optionIndices},
    result.rows[index],
    `Case ${index}`
  );
}
const session = createGemma4V1E4BSession(tokenizer, {
  supportsPrefixReuse: true,
  async run(_state, questions) {
    return questions.map(() => [0, 0]);
  },
  releaseCachedMemory() {},
  dispose() {}
});
try {
  const response = await session.systemOne({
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
  assert.deepEqual(Object.keys(response.answers), result.answerKeys);
  const first = response.answers['10'];
  assert.equal(first?.type, 'choice');
  if (first?.type !== 'choice') throw new Error('Expected choice answer.');
  assert.deepEqual(Object.keys(first.probabilities), result.choiceKeys);
  assert.deepEqual(response.answers, result.orderedAnswers);
} finally {
  await session.dispose();
}
console.log(
  JSON.stringify({
    upstream: revision,
    seed: 4729,
    cases: inputs.length,
    mismatches: 0,
    pythonTokenizers: result.tokenizersVersion,
    numericKeyResponseParity: true
  })
);

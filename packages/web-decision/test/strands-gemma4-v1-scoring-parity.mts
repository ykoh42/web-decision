// Run with: node --import tsx test/strands-gemma4-v1-scoring-parity.mts CHECKPOINT UPSTREAM PYTHON
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  finishStrandsGemma4Answer,
  packPinnedStrandsGemma4V1Request,
  type Gemma4Answer,
  type Gemma4QuestionType
} from '../src/strands/gemma4-protocol.mjs';

const revision = 'c3c845782095b31d438963ac2afcdfe41b49f757';
const [checkpointArg, upstreamArg, python] = process.argv.slice(2);
if (!checkpointArg || !upstreamArg || !python || process.argv.length !== 5)
  throw new Error('Provide checkpoint directory, upstream checkout, and Python executable.');
const checkpoint = resolve(checkpointArg),
  upstream = resolve(upstreamArg);
const git = (...args: string[]) => execFileSync('git', ['-C', upstream, ...args], {encoding: 'utf8'}).trim();
assert.equal(git('rev-parse', 'HEAD'), revision);
assert.equal(git('status', '--porcelain'), '');
const configBytes = readFileSync(join(checkpoint, 'strands_decider_config.json'));
const pins: Record<string, string> = {
  f2620549fc4f6533f58bef44de2e3d7a5d503b3d590f291965c7560006bd028b: 'E4B v1',
  d323b2b07fdbcb911df601cdf50457ba62fc51c7d58538a4c457b34a290efbde: 'E2B v1'
};
const model = pins[createHash('sha256').update(configBytes).digest('hex')];
assert.ok(model, 'Unexpected model configuration');
const source = JSON.parse(configBytes.toString('utf8')) as {
  temperature_by_kind: Record<Gemma4QuestionType, number>;
  ordinal_smoothing: number;
};
const config = {temperatureByKind: source.temperature_by_kind, ordinalSmoothing: source.ordinal_smoothing};
type Case = {type: Gemma4QuestionType; logits: number[]};
const cases: Case[] = [];
const value = new Float32Array(1),
  bits = new Uint32Array(value.buffer);
for (let i = 1; i <= 1000; i++) {
  value[0] = i / 100;
  const first = value[0]!;
  bits[0] = bits[0]! + 1;
  cases.push({type: 'choice', logits: [first, value[0]!]});
}
for (const count of [3, 10, 255]) {
  for (let i = 1; i <= 80; i++) {
    value[0] = i / 100;
    const first = value[0]!;
    bits[0] = bits[0]! + 1;
    const logits = Array.from({length: count}, () => -80);
    const position = i % (count - 1);
    logits[position] = first;
    logits[position + 1] = value[0]!;
    cases.push({type: 'choice', logits});
  }
}
for (let i = 1; i < 10000; i += 5) {
  const probability = (i + 0.5) / 10000;
  cases.push({
    type: 'noul',
    logits: [0, Math.fround(Math.log(probability / (1 - probability)) * config.temperatureByKind.noul)]
  });
}
let seed = 104729;
const random = () => (seed = (seed * 16807) % 2147483647);
for (let index = 0; index < 1200; index++) {
  const type = (['noul', 'choice', 'score'] as const)[index % 3]!;
  const counts = type === 'noul' ? [2] : type === 'choice' ? [2, 3, 10, 255] : [2, 3, 10];
  const count = counts[random() % counts.length]!;
  const logits = Array.from({length: count}, () => Math.fround((random() / 2147483647 - 0.5) * 20));
  cases.push({type, logits});
}
cases.push(
  {type: 'noul', logits: [0, 0]},
  {type: 'choice', logits: [1, 1]},
  {type: 'score', logits: [1, 1, 1]},
  {type: 'noul', logits: [0, 1e30]},
  {type: 'noul', logits: [0, -1e30]}
);
const script = fileURLToPath(
  new URL('../../../scripts/strands/gemma4_v1_e4b/scoring_parity_reference.py', import.meta.url)
);
const oracle = JSON.parse(
  execFileSync(python, [script, join(checkpoint, 'strands_decider_config.json')], {
    input: JSON.stringify(cases),
    encoding: 'utf8',
    maxBuffer: 32 * 1024 * 1024,
    env: {...process.env, PYTHONPATH: join(upstream, 'src'), PYTHONDONTWRITEBYTECODE: '1', OMP_NUM_THREADS: '2'}
  })
) as {
  rows: {probabilities: number[]; answer: Gemma4Answer}[];
  edges: Record<string, number[] | null>;
  specialState: string;
};
const expected = oracle.rows;
assert.equal(expected.length, cases.length);
let numericDifferences = 0,
  maximumDifference = 0,
  caseHasDifference = false;
const casesWithDifferences = {adjacentTies: 0, roundingBoundaries: 0, randomAndExtremes: 0};
function compareNumbers(actual: unknown, original: unknown, label: string) {
  if (typeof actual === 'number' && typeof original === 'number') {
    const difference = Math.abs(actual - original);
    if (difference) {
      numericDifferences++;
      caseHasDifference = true;
    }
    maximumDifference = Math.max(maximumDifference, difference);
    assert.ok(difference <= 0.000101, `${label}: ${actual} versus ${original}`);
  } else if (actual && original && typeof actual === 'object' && typeof original === 'object') {
    const left = actual as Record<string, unknown>,
      right = original as Record<string, unknown>;
    assert.deepEqual(Object.keys(left), Object.keys(right), `${label} keys`);
    for (const key of Object.keys(right)) compareNumbers(left[key], right[key], `${label}.${key}`);
  } else {
    assert.equal(actual, original, label);
  }
}
for (const [index, item] of cases.entries()) {
  const count = item.logits.length;
  const options =
    item.type === 'noul'
      ? ['false', 'true']
      : Array.from({length: count}, (_, i) => (item.type === 'score' ? String(i) : `option-${i}`));
  const row = {type: item.type, options, descriptions: Array.from({length: count}, (_, i) => `level-${i}`)};
  const answer = finishStrandsGemma4Answer(row, new Float32Array(item.logits), config);
  caseHasDifference = false;
  compareNumbers(answer, expected[index]!.answer, `case ${index}`);
  if (caseHasDifference) {
    const group = index < 1240 ? 'adjacentTies' : index < 3240 ? 'roundingBoundaries' : 'randomAndExtremes';
    casesWithDifferences[group]++;
  }
}
assert.deepEqual(oracle.edges, {
  negativeInfinity: [1, 0],
  allNegativeInfinity: null,
  positiveInfinity: null,
  nan: null,
  finiteOverflow: null,
  finiteUnderflow: [1, 0]
});
assert.deepEqual(finishStrandsGemma4Answer({type: 'noul', options: ['false', 'true']}, [0, -Infinity], config), {
  type: 'noul',
  noul: 0
});
for (const invalid of [NaN, Infinity])
  assert.throws(() => finishStrandsGemma4Answer({type: 'noul', options: ['false', 'true']}, [0, invalid], config));
assert.throws(() =>
  finishStrandsGemma4Answer({type: 'noul', options: ['false', 'true']}, [0, 3.4028234663852886e38], {
    ...config,
    temperatureByKind: {...config.temperatureByKind, noul: 0.5}
  })
);
assert.throws(() =>
  finishStrandsGemma4Answer({type: 'noul', options: ['false', 'true']}, [-Infinity, -Infinity], config)
);
const tokenizer = {
  encode(text: string, {add_special_tokens}: {add_special_tokens: boolean}) {
    return {ids: [...(add_special_tokens ? [2] : []), ...Array.from(text, (character) => character.codePointAt(0)!)]};
  },
  decode(ids: number[]) {
    return String.fromCodePoint(...ids);
  }
};
const packed = packPinnedStrandsGemma4V1Request(tokenizer, {
  state: {nan: NaN, inf: Infinity, negative: -Infinity, negativeZero: -0},
  questions: {q: {type: 'noul', instructions: 'Check'}}
});
assert.equal(packed.rows[0]!.stateText, oracle.specialState);
console.log(
  JSON.stringify({
    model,
    upstream: revision,
    seed: 104729,
    cases: cases.length,
    choiceMismatches: 0,
    numericDifferences,
    casesWithDifferences,
    maximumDifference,
    edgeParity: true
  })
);

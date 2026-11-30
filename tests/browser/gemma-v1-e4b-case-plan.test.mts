import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {e4bCasePlan, type CaseFixture} from './gemma-v1-e4b-case-plan.mjs';

const fixtures = JSON.parse(
  await readFile(new URL('../../scripts/strands/gemma4_v1_e4b/e4b_reference_requests.json', import.meta.url), 'utf8')
) as CaseFixture[];

test('plans all 33 questions as separate, ordered and resumable requests', () => {
  const all = e4bCasePlan(fixtures, ['batch-33']);
  assert.equal(all.length, 33);
  assert.equal(all[0]!.id, 'batch-33-00');
  assert.deepEqual(all[0]!.selection, ['q-00']);
  assert.equal(all[32]!.id, 'batch-33-32');
  assert.deepEqual(e4bCasePlan(fixtures, ['batch-33'], 4, 6), all.slice(4, 6));
  assert.throws(() => e4bCasePlan(fixtures, ['batch-33'], 0, 34));
  assert.throws(() => e4bCasePlan(fixtures, ['choice-min'], 0, 1));
});

test('executes the unchanged 33-question fixture as one separately identified request', () => {
  const units = e4bCasePlan(fixtures, ['batch-33'], undefined, undefined, 'whole');
  assert.equal(units.length, 1);
  assert.equal(units[0]!.id, 'batch-33-whole');
  assert.equal(Object.keys(units[0]!.request.questions).length, 33);
  assert.equal(units[0]!.selection, undefined);
  assert.deepEqual(units[0]!.expectedUsage, {input_tokens: 2330, output_tokens: 33});
  assert.throws(() => e4bCasePlan(fixtures, ['batch-33'], 0, 2, 'whole'));
  const altered = structuredClone(fixtures);
  const batch = altered.find((item) => item.name === 'batch-33')!;
  delete batch.request.questions['q-00'];
  assert.throws(() => e4bCasePlan(altered, ['batch-33'], undefined, undefined, 'whole'));
});

test('constructs the original tokenizer-derived 4096/4097 boundaries', () => {
  const [inside, outside, extended] = e4bCasePlan(fixtures, ['context-4096', 'context-4097', 'context-4097-extended']);
  assert.equal((inside!.request.state as string).length, ' token'.length * 4025);
  assert.equal(inside!.tokenCount, 4096);
  assert.equal(inside!.expected, 'result');
  assert.equal(outside!.tokenCount, 4097);
  assert.equal(outside!.expected, 'context-overflow');
  assert.equal(extended!.maxLength, 4097);
  assert.deepEqual(extended!.request, outside!.request);
});

test('does not collapse non-batch requests or accept duplicate and unknown cases', () => {
  const result = e4bCasePlan(fixtures, ['mixed', 'choice-min']);
  assert.equal(result.length, 2);
  assert.equal(Object.keys(result[0]!.request.questions).length, 3);
  assert.throws(() => e4bCasePlan(fixtures, ['mixed', 'mixed']));
  assert.throws(() => e4bCasePlan(fixtures, ['unknown']));
});

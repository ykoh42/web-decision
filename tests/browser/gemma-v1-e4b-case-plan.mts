import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';

export type CaseFixture = Readonly<{name: string; request: {state: unknown; questions: Record<string, unknown>}}>;
export type CaseUnit = Readonly<{
  id: string;
  caseName: string;
  request: {state: unknown; questions: Record<string, unknown>};
  requestSha256: string;
  selection?: readonly string[];
  expected: 'result' | 'context-overflow';
  maxLength?: number;
  tokenCount?: number;
  expectedUsage?: Readonly<{input_tokens: number; output_tokens: number}>;
}>;
const digest = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex');

function boundary(name: string): CaseUnit | undefined {
  const mapping: Record<string, {total: number; repeats: number; maxLength?: number}> = {
    'context-4095': {total: 4095, repeats: 4024},
    'context-4096': {total: 4096, repeats: 4025},
    'context-4097': {total: 4097, repeats: 4026},
    'context-4097-extended': {total: 4097, repeats: 4026, maxLength: 4097}
  };
  const entry = mapping[name];
  if (!entry) return undefined;
  const request = {state: ' token'.repeat(entry.repeats), questions: {q: {type: 'noul', instructions: 'Check'}}};
  return {
    id: name,
    caseName: name,
    request,
    requestSha256: digest(request),
    tokenCount: entry.total,
    expected: name === 'context-4097' ? 'context-overflow' : 'result',
    ...(entry.maxLength ? {maxLength: entry.maxLength} : {})
  };
}

function fixtureUnits(
  fixture: CaseFixture,
  from: number | undefined,
  to: number | undefined,
  batchMode: 'split' | 'whole'
): CaseUnit[] {
  const names = Object.keys(fixture.request.questions);
  assert.ok(names.length > 0, 'Fixture has no questions.');
  if (fixture.name !== 'batch-33') {
    assert.equal(from, undefined, 'Question slicing is available only for batch-33.');
    assert.equal(to, undefined, 'Question slicing is available only for batch-33.');
    return [
      {
        id: fixture.name,
        caseName: fixture.name,
        request: fixture.request,
        requestSha256: digest(fixture.request),
        expected: 'result'
      }
    ];
  }
  if (batchMode === 'whole') {
    assert.equal(from, undefined, 'Whole batch does not support question slicing.');
    assert.equal(to, undefined, 'Whole batch does not support question slicing.');
    const requestSha256 = digest(fixture.request);
    assert.equal(requestSha256, 'e7a7dc30477fba2057eb71ccb5698e503c086e81df05ebbbe7aa1ebbc442f8e5');
    return [
      {
        id: 'batch-33-whole',
        caseName: fixture.name,
        request: fixture.request,
        requestSha256,
        expected: 'result',
        expectedUsage: {input_tokens: 2330, output_tokens: 33}
      }
    ];
  }
  const start = from ?? 0,
    end = to ?? names.length;
  assert.ok(
    Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && start < end && end <= names.length
  );
  return names.slice(start, end).map((name, index) => {
    const request = {state: fixture.request.state, questions: {[name]: fixture.request.questions[name]}};
    return {
      id: `${fixture.name}-${String(start + index).padStart(2, '0')}`,
      caseName: fixture.name,
      request,
      requestSha256: digest(request),
      selection: [name],
      expected: 'result'
    };
  });
}

/** Split the 33-question fixture into independently journaled one-question requests. */
export function e4bCasePlan(
  fixtures: readonly CaseFixture[],
  names: readonly string[],
  from?: number,
  to?: number,
  batchMode: 'split' | 'whole' = 'split'
) {
  assert.ok(batchMode === 'split' || batchMode === 'whole', 'Invalid batch mode.');
  assert.ok(names.length > 0 && new Set(names).size === names.length, 'Specify distinct E4B cases.');
  if (from !== undefined || to !== undefined) assert.deepEqual(names, ['batch-33']);
  const index = new Map(fixtures.map((item) => [item.name, item]));
  assert.equal(index.size, fixtures.length, 'Duplicate E4B fixtures.');
  return names.flatMap((name) => {
    const edge = boundary(name);
    if (edge) return [edge];
    const fixture = index.get(name);
    assert.ok(fixture, `Unknown E4B case: ${name}`);
    return fixtureUnits(fixture, from, to, batchMode);
  });
}

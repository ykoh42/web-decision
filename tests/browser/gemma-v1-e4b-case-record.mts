import assert from 'node:assert/strict';
import type {CaseUnit} from './gemma-v1-e4b-case-plan.mjs';

export type CaseIdentity = Readonly<{
  sourceCommit: string;
  producerSha256: string;
  archiveSha256: string;
  seedSha256: string;
  referenceSha256: string | null;
  releaseMode: 'once' | 'each' | 'none';
}>;
export type CaseRecord = Readonly<{
  status: 'completed-case-unit';
  releaseApproved: false;
  identity: CaseIdentity;
  unit: CaseUnit;
  outcome:
    | {kind: 'result'; result: {model: string; usage: unknown; answers: Record<string, unknown>}}
    | {kind: 'context-overflow'; code: string; message: string};
  comparison: {status: string; releaseApproved: false};
  sameSessionAfterRelease: boolean;
  execution: {runId: string; precedingReleasedUnitId: string | null; releaseCompleted: boolean};
  offlineRequests: readonly string[];
  gpu: {errors: readonly string[]; losses: readonly string[]; rejectedShaders: number};
}>;

export function shouldReleaseE4BMemory(mode: CaseIdentity['releaseMode'], previousReleases: number) {
  assert.ok(Number.isSafeInteger(previousReleases) && previousReleases >= 0);
  return mode === 'each' || (mode === 'once' && previousReleases === 0);
}

/** Only reuse an exact, fully completed unit under the same producer, archive and seed. */
export function assertCompletedE4BCase(value: unknown, identity: CaseIdentity, unit: CaseUnit) {
  assert.ok(value && typeof value === 'object');
  const record = value as CaseRecord;
  assert.equal(record.status, 'completed-case-unit');
  assert.equal(record.releaseApproved, false);
  assert.deepEqual(record.identity, identity);
  assert.deepEqual(record.unit, unit);
  assert.equal(typeof record.sameSessionAfterRelease, 'boolean');
  assert.ok(record.execution && /^[a-f0-9-]{36}$/u.test(record.execution.runId));
  assert.equal(typeof record.execution.releaseCompleted, 'boolean');
  if (identity.releaseMode === 'none') assert.equal(record.execution.releaseCompleted, false);
  if (identity.releaseMode === 'each') assert.equal(record.execution.releaseCompleted, true);
  assert.ok(
    record.execution.precedingReleasedUnitId === null || typeof record.execution.precedingReleasedUnitId === 'string'
  );
  assert.equal(
    record.sameSessionAfterRelease,
    record.execution.precedingReleasedUnitId !== null && record.outcome.kind === 'result'
  );
  assert.deepEqual(record.offlineRequests, []);
  assert.deepEqual(record.gpu, {errors: [], losses: [], rejectedShaders: 0});
  assert.equal(record.comparison.releaseApproved, false);
  if (unit.expected === 'context-overflow') {
    assert.equal(record.outcome.kind, 'context-overflow');
    assert.equal(record.outcome.code, 'INVALID_INPUT');
    assert.equal(record.outcome.message, 'Question q exceeds the 4096-token context window.');
    assert.equal(record.comparison.status, 'boundary-not-numeric');
  } else {
    assert.equal(record.outcome.kind, 'result');
    assert.equal(record.outcome.result.model, 'strands-decider-e4b-gemma4-v1-2610');
    assert.deepEqual(Object.keys(record.outcome.result.answers), Object.keys(unit.request.questions));
    if (unit.tokenCount)
      assert.deepEqual(record.outcome.result.usage, {input_tokens: unit.tokenCount, output_tokens: 1});
    if (unit.expectedUsage) assert.deepEqual(record.outcome.result.usage, unit.expectedUsage);
    assert.equal(record.comparison.status, unit.tokenCount ? 'boundary-not-numeric' : 'measured-not-release-approved');
  }
  return record;
}

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {e4bCasePlan} from './gemma-v1-e4b-case-plan.mjs';
import {assertCompletedE4BCase, shouldReleaseE4BMemory, type CaseIdentity} from './gemma-v1-e4b-case-record.mjs';

const unit = e4bCasePlan([], ['context-4097'])[0]!;
const identity: CaseIdentity = {
  sourceCommit: 'c',
  producerSha256: 'p',
  archiveSha256: 'a',
  seedSha256: 's',
  referenceSha256: null,
  releaseMode: 'once'
};
const valid = {
  status: 'completed-case-unit',
  releaseApproved: false,
  identity,
  unit,
  outcome: {
    kind: 'context-overflow',
    code: 'INVALID_INPUT',
    message: 'Question q exceeds the 4096-token context window.'
  },
  comparison: {status: 'boundary-not-numeric', releaseApproved: false},
  sameSessionAfterRelease: false,
  execution: {runId: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', precedingReleasedUnitId: null, releaseCompleted: true},
  offlineRequests: [],
  gpu: {errors: [], losses: [], rejectedShaders: 0}
};

test('resumes only the exact completed unit under the same package and seed', () => {
  assert.deepEqual(assertCompletedE4BCase(valid, identity, unit), valid);
  assert.throws(() => assertCompletedE4BCase(valid, {...identity, archiveSha256: 'different'}, unit));
  assert.throws(() => assertCompletedE4BCase({...valid, status: 'started'}, identity, unit));
  assert.throws(() => assertCompletedE4BCase({...valid, releaseApproved: true}, identity, unit));
  assert.throws(() => assertCompletedE4BCase({...valid, offlineRequests: ['https://example.com']}, identity, unit));
  assert.throws(() => assertCompletedE4BCase({...valid, sameSessionAfterRelease: true}, identity, unit));
  const afterRelease = {
    ...valid,
    sameSessionAfterRelease: false,
    execution: {...valid.execution, precedingReleasedUnitId: 'previous-unit'}
  };
  assert.deepEqual(assertCompletedE4BCase(afterRelease, identity, unit), afterRelease);
  assert.throws(() => assertCompletedE4BCase({...afterRelease, sameSessionAfterRelease: true}, identity, unit));
  assert.throws(() =>
    assertCompletedE4BCase(
      {...valid, outcome: {kind: 'context-overflow', code: 'OUT_OF_MEMORY', message: 'bad'}},
      identity,
      unit
    )
  );
});

test('releases once by default without flushing every remaining request', () => {
  assert.equal(shouldReleaseE4BMemory('once', 0), true);
  assert.equal(shouldReleaseE4BMemory('once', 1), false);
  assert.equal(shouldReleaseE4BMemory('each', 1), true);
  assert.equal(shouldReleaseE4BMemory('none', 0), false);
  assert.throws(() => shouldReleaseE4BMemory('once', -1));
});

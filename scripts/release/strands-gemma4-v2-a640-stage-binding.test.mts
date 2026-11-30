import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {assertPersistentStageBindings} from './strands-gemma4-v2-a640-stage-binding.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';

const bytes = (value: unknown) => Buffer.from(JSON.stringify(value));
const hash = (value: Uint8Array) => createHash('sha256').update(value).digest('hex');
const producerSha256 = 'a'.repeat(64);
function fixture(phase: '32k' | 'corpus') {
  const rawName = phase === '32k' ? 'raw-32k.json' : 'raw-rows.jsonl';
  const inputs = {archive: a640LongIdentity.archive, sourceCommit: a640LongIdentity.sourceCommit};
  const startedAt = '2026-01-01T00:00:00Z';
  const started = bytes({status: 'started-not-release-evidence', phase, startedAt, before: inputs});
  const resources = bytes({synthetic: true});
  const report = bytes({synthetic: true});
  const raw = bytes({synthetic: true});
  const online = bytes({synthetic: 'online'});
  const local = bytes({synthetic: 'local'});
  const completed = bytes({
    status: 'completed-exact-e2bv2-persistent-stage',
    phase,
    sourceCommit: a640LongIdentity.sourceCommit,
    archiveSha256: a640LongIdentity.archive.sha256,
    releaseApproved: false,
    inputs,
    startedAt,
    startedSha256: hash(started),
    resourcesSha256: hash(resources),
    exit: {playwrightExitCode: 0, signal: null, processGroupExited: true},
    result: {
      playwrightSha256: hash(report),
      rawSha256: hash(raw),
      ...(phase === '32k' ? {onlineSha256: hash(online), localRangesSha256: hash(local)} : {})
    },
    checkedAt: '2026-01-01T00:00:00Z'
  });
  const files = {
    'complete.json': completed,
    'playwright.json': report,
    'started.json': started,
    'resources.jsonl': resources,
    [rawName]: raw,
    ...(phase === '32k' ? {'model-online.json': online, 'local-ranges.json': local} : {})
  };
  const process = bytes({
    format: 'a640-e2bv2-persistent-worker-exit-0',
    phase,
    sourceCommit: a640LongIdentity.sourceCommit,
    archiveSha256: a640LongIdentity.archive.sha256,
    producerSha256,
    code: 0,
    signal: null,
    releaseApproved: false,
    workerClosedAt: '2026-01-01T00:00:01Z',
    files: Object.fromEntries(Object.entries(files).map(([name, value]) => [name, hash(value)]))
  });
  return {phase, inputs, producerSha256, files: {...files, 'verified-process.json': process}};
}

test('synthetic stages reject changed, missing, failed, old-candidate or wrong-producer receipts', () => {
  for (const phase of ['32k', 'corpus'] as const) {
    const value = fixture(phase);
    assert.doesNotThrow(() => assertPersistentStageBindings(value));
    for (const name of Object.keys(value.files)) {
      const modified = {...value.files, [name]: bytes({tampered: true})};
      assert.throws(() => assertPersistentStageBindings({...value, files: modified}));
      const missing = {...value.files};
      delete missing[name as keyof typeof missing];
      assert.throws(() => assertPersistentStageBindings({...value, files: missing}));
    }
    const process = JSON.parse(value.files['verified-process.json'].toString());
    for (const change of [
      {archiveSha256: '69574de135185770ba825f58b4ce294b0d2e0189a72a22e4dd8ba7e030b6a923'},
      {producerSha256: 'b'.repeat(64)},
      {code: 1},
      {signal: 'SIGTERM'},
      {phase: phase === '32k' ? 'corpus' : '32k'},
      {workerClosedAt: '2025-01-01T00:00:00Z'},
      {releaseApproved: true}
    ])
      assert.throws(() =>
        assertPersistentStageBindings({
          ...value,
          files: {...value.files, 'verified-process.json': bytes({...process, ...change})}
        })
      );
  }
});

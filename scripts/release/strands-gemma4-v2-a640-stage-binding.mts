import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {record} from './curated-gpu-evidence.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';

const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = (bytes: Uint8Array) => record(JSON.parse(Buffer.from(bytes).toString('utf8')), 'Invalid stage receipt');

/** Only bindings: caller must validate the raw report, producer closure and resources. */
export function assertPersistentStageBindings(options: {
  phase: '32k' | 'corpus';
  files: Record<string, Buffer>;
  producerSha256: string;
  inputs: unknown;
}) {
  const {phase, files, producerSha256, inputs} = options;
  const rawName = phase === '32k' ? 'raw-32k.json' : 'raw-rows.jsonl';
  const required = [
    'complete.json',
    'playwright.json',
    'started.json',
    'resources.jsonl',
    rawName,
    ...(phase === '32k' ? ['model-online.json', 'local-ranges.json'] : [])
  ];
  assert.deepEqual(Object.keys(files).sort(), [...required, 'verified-process.json'].sort());
  const hashes = Object.fromEntries(required.map((name) => [name, sha256(files[name]!)]));
  const started = json(files['started.json']!);
  const completed = json(files['complete.json']!);
  const process = json(files['verified-process.json']!);
  assert.equal(started.status, 'started-not-release-evidence');
  assert.equal(started.phase, phase);
  assert.deepEqual(started.before, inputs);
  assert.equal(completed.status, 'completed-exact-e2bv2-persistent-stage');
  assert.equal(completed.phase, phase);
  assert.equal(started.startedAt, completed.startedAt);
  assert.ok(typeof started.startedAt === 'string' && Number.isFinite(Date.parse(started.startedAt)));
  assert.equal(completed.sourceCommit, a640LongIdentity.sourceCommit);
  assert.equal(completed.archiveSha256, a640LongIdentity.archive.sha256);
  assert.equal(completed.releaseApproved, false);
  assert.deepEqual(completed.inputs, inputs);
  assert.equal(completed.startedSha256, hashes['started.json']);
  assert.equal(completed.resourcesSha256, hashes['resources.jsonl']);
  const child = record(completed.exit, 'Missing Playwright exit');
  assert.deepEqual([child.playwrightExitCode, child.signal, child.processGroupExited], [0, null, true]);
  const result = record(completed.result, 'Missing stage result');
  assert.equal(result.playwrightSha256, hashes['playwright.json']);
  assert.equal(result.rawSha256, hashes[rawName]);
  if (phase === '32k') {
    assert.equal(result.onlineSha256, hashes['model-online.json']);
    assert.equal(result.localRangesSha256, hashes['local-ranges.json']);
  }
  assert.equal(process.format, 'a640-e2bv2-persistent-worker-exit-0');
  assert.equal(process.phase, phase);
  assert.equal(process.sourceCommit, a640LongIdentity.sourceCommit);
  assert.equal(process.archiveSha256, a640LongIdentity.archive.sha256);
  assert.equal(process.producerSha256, producerSha256);
  assert.deepEqual([process.code, process.signal, process.releaseApproved], [0, null, false]);
  assert.deepEqual(process.files, hashes);
  assert.ok(typeof process.workerClosedAt === 'string' && typeof completed.checkedAt === 'string');
  assert.ok(
    Number.isFinite(Date.parse(process.workerClosedAt)) &&
      Date.parse(process.workerClosedAt) >= Date.parse(completed.checkedAt)
  );
  return {hashes, started, completed, process};
}

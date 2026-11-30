import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import test from 'node:test';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';
import {verifyA640LongRecord} from './strands-gemma4-v2-a640-long-record.mts';
import {verifyA640OfflineBootstrap} from './strands-gemma4-v2-a640-bootstrap.mts';
import {validateGemmaV2CpuReferences} from './strands-gemma4-v2-source-reference.mts';
import type {ArchiveInfo} from './verify-release-evidence.ts';
import {findGemmaV2ScorerPin} from '../../tests/browser/gemma-v2-raw-capture.mts';
import {gemmaV2ArchiveTokenizerSha256} from '../../tests/browser/gemma-v2-exact-archive-page.mts';

// Set WEB_DECISION_A640_INSTALLED_PACKAGE to the exact installed 0.9.0 package.
const digest = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
test('synthetic 32K validates actual installed assets and rejects changed result and delivered bytes', async () => {
  const installedRoot = process.env.WEB_DECISION_A640_INSTALLED_PACKAGE;
  assert.ok(installedRoot, 'Set WEB_DECISION_A640_INSTALLED_PACKAGE to the exact 0.9.0 installed package.');
  const names = [
    'dist/index.js',
    'dist/strands-gemma4-v2-BOYKNbqD.js',
    'dist/gemma4-v2/graph.wasm',
    'dist/gemma4-v2/local.bin',
    'dist/gemma4-v2/global.bin',
    'dist/gemma4-v2/scoring.bin'
  ];
  const archive: ArchiveInfo = {
    archivePath: 'synthetic',
    archiveSha256: a640LongIdentity.archive.sha256,
    installedRoot,
    packageName: 'web-decision',
    packageVersion: '0.9.0',
    packageTreeSha256: a640LongIdentity.archive.packageTreeSha256,
    bundleSha256: a640LongIdentity.archive.bundleSha256,
    bundlePath: join(installedRoot, 'dist/index.js'),
    installedPackagePathSha256: '',
    entryPathSha256: '',
    archiveFiles: names
  };
  const cpu = await readFile('tests/fixtures/strands-gemma4-v2-upstream-cpu-reference.json');
  const reference = validateGemmaV2CpuReferences(cpu)['text-32768']!;
  const referenceResponse = JSON.parse(JSON.parse(cpu.toString('utf8')).cases['text-32768'].resultJson) as {
    model: string;
    answers: Record<string, unknown>;
    usage: {input_tokens: number; output_tokens: number};
  };
  const response = {...referenceResponse, model: 'strands-decider-e2b-gemma4-v2-2611'};
  const served = Object.fromEntries(
    await Promise.all(names.map(async (name) => [name, digest(await readFile(join(installedRoot, name)))]))
  );
  const scorer = await findGemmaV2ScorerPin(installedRoot, names);
  const bootstrap = {
    tokenizerServed: true,
    tokenizerSha256: gemmaV2ArchiveTokenizerSha256,
    served: {'dist/index.js': served['dist/index.js'], [scorer.path]: served[scorer.path]}
  };
  await assert.doesNotReject(verifyA640OfflineBootstrap(bootstrap, archive, scorer.path));
  await assert.rejects(
    verifyA640OfflineBootstrap(
      {...bootstrap, served: {...bootstrap.served, [scorer.path]: 'f'.repeat(64)}},
      archive,
      scorer.path
    )
  );
  const raw = {
    schemaVersion: 1,
    modelId: response.model,
    source: 'pinned-upstream',
    sourceCommit: a640LongIdentity.sourceCommit,
    archive: a640LongIdentity.archive,
    archiveSha256: a640LongIdentity.archive.sha256,
    bundleSha256: a640LongIdentity.archive.bundleSha256,
    packageVersion: '0.9.0',
    releaseApproved: false,
    sourceRevision: 'c3c845782095b31d438963ac2afcdfe41b49f757',
    checkpointRevision: 'a5f32ea1bffe2e91c25c0c641d444e8115e28212',
    requestSha256: reference.requestSha256,
    referenceSha256: '698422709834f58bea9e96d72a191391899b5c4b72d75cf141f8826671053991',
    reference: referenceResponse,
    actual: response,
    scorer,
    browser: {name: 'chromium', version: 'synthetic'},
    hardware: {status: 'Hardware accelerated', renderer: 'synthetic'},
    adapter: {isFallbackAdapter: false},
    transport: {served, tokenizerServed: true, tokenizerSha256: gemmaV2ArchiveTokenizerSha256}
  };
  const check = async (value: object) => {
    const rawBytes = Buffer.from(JSON.stringify(value));
    return verifyA640LongRecord({...value, raw32kSha256: digest(rawBytes)}, rawBytes, archive, cpu);
  };
  await assert.doesNotReject(check(raw));
  await assert.rejects(check({...raw, sourceCommit: '0'.repeat(40)}));
  await assert.rejects(check({...raw, transport: {...raw.transport, tokenizerSha256: '0'.repeat(64)}}));
  await assert.rejects(
    check({...raw, transport: {...raw.transport, served: {...served, 'dist/index.js': '0'.repeat(64)}}})
  );
  await assert.rejects(check({...raw, actual: {...response, usage: {input_tokens: 1, output_tokens: 1}}}));
  await assert.rejects(check({...raw, reference: {...referenceResponse, usage: {input_tokens: 1, output_tokens: 1}}}));
  await assert.rejects(check({...raw, adapter: {isFallbackAdapter: true}}));
  await assert.rejects(
    verifyA640LongRecord({...raw, raw32kSha256: '0'.repeat(64)}, Buffer.from(JSON.stringify(raw)), archive, cpu)
  );
});

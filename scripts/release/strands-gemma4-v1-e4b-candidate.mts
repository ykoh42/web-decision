import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {E4B_V1_STATIC} from '../../packages/web-decision/src/strands/gemma4-v1-e4b-assets.mjs';
import {readE4BV1Inventory} from '../../tests/browser/gemma-v1-e4b-local-checkpoints.mjs';
import {remoteCheckpointTarget, verifyRemoteObservation} from '../../tests/browser/gemma-v1-e4b-remote-evidence.mjs';
import {verifyGemmaArchiveResources} from '../../tests/browser/gemma-v2-exact-archive-page.mjs';
import {archiveIdentity, cleanSourceCommit, sha256} from './curated-gpu-evidence.mjs';
import {verifyTvmBuildEvidence} from './tvm-build-evidence.ts';
import {loadTvmPin} from './tvm-provenance-pin.mjs';
import {canonicalSha256, verifyArchiveInstall} from './verify-release-evidence.ts';

const modelId = 'strands-decider-e4b-gemma4-v1-2610';
const sourceCommit = '46b3a81e5423815963c938e565eb5c86b88fa0b2';
const archiveSha = 'e38a8aa97c9d06fbd0000d5e162cf4a17bf6c9d17aceb01f29b733fdcb6396c9';
type Json = Record<string, unknown>;
type Attachment = {name: string; body?: string; contentType?: string};
type TestResult = {status: string; attachments?: Attachment[]; errors?: unknown[]};
type Suite = {suites?: Suite[]; specs?: {tests: {results: TestResult[]}[]}[]};

function object(value: unknown): Json {
  assert.ok(value && typeof value === 'object' && !Array.isArray(value));
  return value as Json;
}

export function assertReceiptAttachment(report: unknown, receipt: unknown, name: string) {
  const data = object(report);
  const stats = object(data.stats);
  assert.equal(stats.expected, 1);
  assert.equal(stats.unexpected, 0);
  assert.equal(stats.skipped, 0);
  assert.equal(stats.flaky, 0);
  const results: TestResult[] = [];
  function visit(suite: Suite) {
    for (const spec of suite.specs ?? []) for (const test of spec.tests) results.push(...test.results);
    for (const child of suite.suites ?? []) visit(child);
  }
  assert.ok(Array.isArray(data.suites));
  for (const suite of data.suites as Suite[]) visit(suite);
  assert.equal(results.length, 1);
  assert.equal(results[0]!.status, 'passed');
  assert.deepEqual(results[0]!.errors ?? [], []);
  const attachments = (results[0]!.attachments ?? []).filter((item) => item.name === name);
  assert.equal(attachments.length, 1);
  assert.equal(attachments[0]!.contentType, 'application/json');
  assert.ok(attachments[0]!.body);
  assert.deepEqual(JSON.parse(Buffer.from(attachments[0]!.body!, 'base64').toString()), receipt);
}

async function readJson(path: string): Promise<Json> {
  return object(JSON.parse(await readFile(path, 'utf8')));
}

async function verifyNative(source: string, installed: string, evidence: string) {
  const pkg = join(source, 'packages/web-decision');
  const lock = await readJson(join(pkg, 'src/catalog/artifacts.lock.json'));
  const spec = await readJson(join(pkg, 'src/catalog/model-spec.json'));
  const index = await readJson(evidence);
  const byModel = object(lock.byModelId);
  assert.ok(Array.isArray(spec.models) && Array.isArray(index.builds));
  const ids = spec.models.map((item: Json) => item.modelId as string).sort();
  assert.deepEqual([...new Set(index.builds.map((item: Json) => item.modelId))].sort(), ids);
  const models = await Promise.all(
    ids.map(async (id: string) => {
      const item = object(byModel[id]);
      const manifest = object(item.manifest);
      const files = object(manifest.files) as Record<string, {bytes: number; sha256: string}>;
      assert.equal(canonicalSha256(await readJson(join(pkg, manifest.sourcePath as string))), manifest.canonicalSha256);
      assert.ok(Array.isArray(item.bundledRuntimeFiles));
      const sourceArtifacts = Object.fromEntries(
        item.bundledRuntimeFiles.map((file: Json) => [file.manifestName, join(pkg, file.sourcePath as string)])
      );
      return {modelId: id, manifestFiles: files, sourceArtifacts, ...(await loadTvmPin(source, id))};
    })
  );
  const builds = await verifyTvmBuildEvidence(evidence, models, [pkg, installed]);
  const entries = index.builds.filter((item: Json) => item.modelId === modelId);
  assert.equal(entries.length, 1);
  const entry = entries[0] as Json;
  const report = await readJson(resolve(entry.buildRoot as string, entry.report as string));
  assert.equal(report.sourceCommit, sourceCommit);
  assert.equal(report.buildBackend, 'native-tvm');
  assert.equal(report.onnxImportOrExportUsed, false);
  return builds;
}

async function verifyEvidence(candidate: string, source: string) {
  assert.equal(cleanSourceCommit(source), sourceCommit);
  const archivePath = join(candidate, 'web-decision-0.10.0.tgz');
  const installed = join(candidate, 'consumer/node_modules/web-decision');
  const archive = await verifyArchiveInstall(archivePath, installed);
  assert.equal(archive.archiveSha256, archiveSha);
  const identity = archiveIdentity(archive);
  const remote = await readJson(join(candidate, 'remote-receipt.json'));
  const offline = await readJson(join(candidate, 'offline-receipt.json'));
  for (const [kind, receipt] of [
    ['remote', remote],
    ['offline', offline]
  ] as const) {
    assert.equal(receipt.modelId, modelId);
    assert.equal(receipt.sourceCommit, sourceCommit);
    assert.equal(receipt.releaseApproved, false);
    assert.deepEqual(receipt.archive, identity);
    const producer = kind === 'remote' ? 'direct-remote' : 'persistent-offline';
    const bytes = await readFile(join(source, `tests/browser/gemma-v1-e4b-${producer}.spec.ts`));
    assert.equal(receipt.producerSha256, sha256(bytes));
    assertReceiptAttachment(
      await readJson(join(candidate, `${kind}-playwright.json`)),
      receipt,
      kind === 'remote' ? 'e4b-v1-direct-remote.json' : 'e4b-v1-offline-restart.json'
    );
    const served = object(receipt.served);
    await verifyGemmaArchiveResources(
      archive.installedRoot,
      archive.archiveFiles,
      served.served as Record<string, string>,
      ['dist/index.js']
    );
    assert.equal(receipt.wholeCheckpointOnlineDownloadVerified, false);
  }
  assert.equal(remote.status, 'completed-direct-remote-prefixes-and-tokenizer');
  assert.equal(offline.status, 'completed-local-seeded-offline-restart');
  assert.equal(offline.sameArchiveAsSeed, false);
  const base =
    'https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610/resolve/1344d44397c457f3be34b8ff15c593b41248c6bf/';
  const roles = ['base', 'adapter', 'head'] as const;
  const inventories = await Promise.all(
    roles.map(async (role) =>
      readE4BV1Inventory(role, await readFile(join(installed, `assets/strands-gemma4-v1-e4b/${role}.inventory.json`)))
    )
  );
  assert.match(typeof offline.seedSha256 === 'string' ? offline.seedSha256 : '', /^[a-f0-9]{64}$/u);
  assert.match(typeof offline.seedArchiveSha256 === 'string' ? offline.seedArchiveSha256 : '', /^[a-f0-9]{64}$/u);
  assert.notEqual(offline.seedArchiveSha256, archive.archiveSha256);
  assert.deepEqual(
    offline.localCoverage,
    inventories.map((inventory) => ({
      url: `https://huggingface.co/${inventory.repository}/resolve/${inventory.revision}/${inventory.file}`,
      ranges: inventory.chunks.length,
      bytes: inventory.bytes
    }))
  );
  const targets = [
    ...inventories.map((inventory, index) => remoteCheckpointTarget(roles[index]!, inventory)),
    {role: 'tokenizer', url: base + 'tokenizer.json', ...E4B_V1_STATIC.tokenizer},
    {role: 'tokenizerConfig', url: base + 'tokenizer_config.json', ...E4B_V1_STATIC.tokenizerConfig}
  ];
  assert.ok(Array.isArray(remote.observations));
  assert.equal(remote.observations.length, targets.length);
  for (const [index, target] of targets.entries()) verifyRemoteObservation(target, remote.observations[index]);
  assert.deepEqual(offline.gpu, {errors: [], losses: [], rejectedShaders: 0});
  assert.deepEqual(offline.pageErrors, []);
  assert.deepEqual(offline.forbiddenRequests, []);
  assert.equal(object(offline.hardware).status, 'Hardware accelerated');
  assert.equal(object(object(offline.observed).adapter).fallback, false);
  assert.equal(object(offline.observed).ready, true);
  assert.equal(object(object(offline.observed).result).model, modelId);
  assert.equal(object(offline.comparison).status, 'measured-not-release-approved');
  assert.equal(object(offline.comparison).cases, 1);
  assert.equal(object(offline.comparison).questions, 3);
  const builds = await verifyNative(source, installed, join(candidate, 'e4bv1-0.10.0-builds-46b.json'));
  assert.deepEqual(archiveIdentity(await verifyArchiveInstall(archivePath, installed)), identity);
  assert.equal(cleanSourceCommit(source), sourceCommit);
  return {
    status: 'partial-candidate-evidence-linked',
    releaseApproved: false,
    sourceCommit,
    archive: identity,
    nativeBuilds: builds.length,
    limitations: [
      'Remote evidence covers checkpoint prefixes and complete tokenizer only.',
      'Offline evidence uses a profile seeded by a different archive and covers one mixed request.',
      'Boundary and additional reference cases, existing E2B regression and full release gate remain unverified by this check.',
      'Local receipts and report attachments are not cryptographic attestations.'
    ]
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [candidate, source] = process.argv.slice(2);
  assert.ok(candidate && source, 'Provide candidate directory and exact source checkout.');
  console.log(JSON.stringify(await verifyEvidence(resolve(candidate), resolve(source)), null, 2));
}

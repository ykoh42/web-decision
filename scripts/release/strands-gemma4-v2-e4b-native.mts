import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {lstat, readFile, realpath} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {archiveIdentity, cleanSourceCommit, sha256} from './curated-gpu-evidence.mjs';
import {verifyTvmBuildEvidence} from './tvm-build-evidence.js';
import {collectReleaseEvidenceInputs} from './verify-release-evidence.js';
import {e4bPin} from './strands-gemma4-v2-e4b-policy.mjs';

const artifactDirectory = 'assets/strands-gemma4-v2-e4b';
const recipe = 'scripts/strands/gemma4_v2/build_e4b_artifacts.py';
const rebuildSource = '1e5715b47fb92b56c0556227140b230e4b25eb3b';
const rebuildArchive = 'd71873c21d233554c01b17d67b854b3af96db0507e02263e9ddc17d7d9e782d6';
const tvmRevision = '7b5acb32bd271342a24130f4ef439ff6c2e52c6c';
const paths = [
  'scripts/strands/gemma4_v2',
  'packages/web-decision/' + artifactDirectory,
  'packages/web-decision/src/catalog/provenance/strands-gemma4-v2-e4b-conversion.json'
] as const;

type Asset = {bytes: number; sha256: string};
type BuildEntry = {artifact: string; buildRoot: string; wasm: string; report: string};
type NativeInput = {
  source: string;
  archive: string;
  installed: string;
  builds: [{root: string; evidence: string}, {root: string; evidence: string}];
};

export async function verifyE4bArchive(source: string, archive: string, installed: string) {
  assert.equal(await realpath(source), source);
  assert.equal(cleanSourceCommit(source), e4bPin.sourceCommit);
  const result = await collectReleaseEvidenceInputs({
    archivePath: archive,
    installedPackagePath: installed,
    workspaceRoot: source,
    sourcePackageRoot: join(source, 'packages/web-decision')
  });
  assert.deepEqual(archiveIdentity(result.archive), e4bPin.archive);
  const assets = join(result.archive.installedRoot, artifactDirectory);
  const manifest = await readFile(join(assets, 'manifest.json'));
  assert.equal(sha256(manifest), e4bPin.manifestRawSha256);
  const {files} = JSON.parse(manifest.toString('utf8')) as {files: Record<string, Asset>};
  assert.equal(files['graph.wasm']?.sha256, e4bPin.graphSha256);
  assert.equal(files['source-inventory.json']?.sha256, e4bPin.inventorySha256);
  assert.equal(sha256(await readFile(join(result.archive.installedRoot, e4bPin.scorer.path))), e4bPin.scorer.sha256);
  return {assets, files};
}

async function independentFile(file: string) {
  const info = await lstat(file, {bigint: true});
  assert.ok(info.isFile() && info.nlink === 1n && info.ino !== 0n);
  return info.dev.toString() + ':' + info.ino.toString();
}

async function assertReceiptParts(root: string, report: Record<string, unknown>) {
  const files = {
    compilerLogSha256: 'compiler.log',
    startReceiptSha256: 'started.json',
    resourcesSha256: 'resources.jsonl',
    compilerRecipeSha256: 'source/' + recipe
  };
  for (const [field, path] of Object.entries(files))
    assert.equal(report[field], sha256(await readFile(join(root, path))), path);
}

async function verifyRebuild(
  build: NativeInput['builds'][number],
  input: NativeInput,
  {assets, files}: Awaited<ReturnType<typeof verifyE4bArchive>>
) {
  const root = await realpath(build.root);
  const checkout = join(root, 'source');
  assert.equal(cleanSourceCommit(checkout), rebuildSource);
  const raw = JSON.parse(await readFile(build.evidence, 'utf8')) as {builds: BuildEntry[]};
  assert.equal(raw.builds.length, 1);
  const entry = raw.builds[0]!;
  assert.equal(entry.artifact, 'graph.wasm');
  assert.equal(await realpath(resolve(dirname(build.evidence), entry.buildRoot)), root);
  assert.equal(entry.wasm, 'deployment/graph.wasm');
  assert.equal(entry.report, 'report.json');
  const graph = join(root, entry.wasm);
  const reportPath = join(root, entry.report);
  const [verified] = await verifyTvmBuildEvidence(
    build.evidence,
    [
      {
        modelId: e4bPin.modelId,
        manifestFiles: files,
        tvmVersion: '0.27.0.post1',
        tvmSourceRevision: tvmRevision,
        sourceArtifacts: {'graph.wasm': join(assets, 'graph.wasm')},
        reportRequirements: {
          'graph.wasm': {
            buildBackend: 'native-tvm',
            sourceCommit: rebuildSource,
            archiveSha256: rebuildArchive,
            repository: e4bPin.checkpoint.repository,
            checkpointRevision: e4bPin.checkpoint.revision,
            checkpointSha256: e4bPin.checkpoint.sha256,
            sourceInventorySha256: e4bPin.inventorySha256,
            conversionSubsetReceiptSha256: '01237f76a9c85e64b19f838eed5b999c2d79cb61e58e57fb21a5d2a61ec1e473',
            gpuExecuted: false
          }
        }
      }
    ],
    [input.source, checkout, input.installed]
  );
  assert.ok(verified);
  const bytes = await readFile(reportPath);
  assert.equal(sha256(bytes), verified.reportSha256);
  const report = JSON.parse(bytes.toString('utf8'));
  assert.equal(report.buildEnvironment.emscripten.revision, 'd7b4130688bfa348392b921ab04015aa15c4f154');
  assert.match(report.buildEnvironment.emscripten.version, /4\.0\.23 \(7a5d93b50f6a3a35e85a0d2fc9e667b8498e6aed\)$/u);
  assert.deepEqual(report.buildEnvironment.nativeTvm.source.patches, []);
  await assertReceiptParts(root, report);
  for (const [name, expected] of Object.entries(files)) {
    const built = await readFile(join(root, 'deployment', name));
    assert.deepEqual({bytes: built.length, sha256: sha256(built)}, expected, name);
    assert.deepEqual(built, await readFile(join(assets, name)), name);
  }
  return {
    evidenceSha256: verified.evidenceSha256,
    reportSha256: verified.reportSha256,
    wasmSha256: verified.sha256,
    identities: [await independentFile(graph), await independentFile(reportPath)]
  };
}

export async function verifyE4bNative(input: NativeInput) {
  assert.equal(input.builds.length, 2);
  const pinned = await verifyE4bArchive(input.source, input.archive, input.installed);
  execFileSync('git', [
    '--no-optional-locks',
    '--no-replace-objects',
    '-C',
    input.source,
    'diff',
    '--exit-code',
    rebuildSource,
    e4bPin.sourceCommit,
    '--',
    ...paths
  ]);
  const builds = [];
  for (const build of input.builds) builds.push(await verifyRebuild(build, input, pinned));
  const [a, b] = builds;
  assert.ok(a && b);
  assert.notEqual(a.reportSha256, b.reportSha256);
  assert.equal(new Set([...a.identities, ...b.identities]).size, 4, 'Two independent native builds are required.');
  assert.equal(cleanSourceCommit(input.source), e4bPin.sourceCommit);
  const receipts = builds.map(({evidenceSha256, reportSha256, wasmSha256}) => ({
    evidenceSha256,
    reportSha256,
    wasmSha256
  }));
  assert.deepEqual(receipts, e4bPin.native, 'The original independent native receipts differ.');
  return receipts;
}

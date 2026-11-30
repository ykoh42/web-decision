import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {link, mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {verifyTvmBuildEvidence, type TvmBuildModel} from './tvm-build-evidence.ts';

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), 'web-decision-tvm-evidence-'));
  const bytes = Buffer.from('independent TVM build');
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  const models: TvmBuildModel[] = [
    {modelId: 'model-a', tvmVersion: '0.27.0', manifestFiles: {'model.wasm': {bytes: bytes.length, sha256}}}
  ];
  const report = {
    evidenceSchema: 'web-decision-tvm-build-v1',
    modelId: 'model-a',
    artifact: 'model.wasm',
    wasm: 'rebuilt.wasm',
    status: 'success',
    target: 'webgpu / wasm32',
    tvmVersion: '0.27.0',
    embeddedBuildRoot: false,
    wasmBytes: bytes.length,
    wasmSha256: sha256
  };
  const record = {
    modelId: 'model-a',
    artifact: 'model.wasm',
    buildRoot: '.',
    wasm: 'rebuilt.wasm',
    report: 'build.json'
  };
  await writeFile(join(root, 'rebuilt.wasm'), bytes);
  await writeFile(join(root, 'build.json'), JSON.stringify(report));
  await writeFile(join(root, 'evidence.json'), JSON.stringify({schemaVersion: 1, builds: [record]}));
  return {root, bytes, sha256, models, report, record, path: join(root, 'evidence.json')};
}

test('matches independently supplied WASM and successful build report to the catalog pin', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  const [result] = await verifyTvmBuildEvidence(f.path, f.models);
  assert.equal(result?.modelId, 'model-a');
  assert.equal(result?.artifact, 'model.wasm');
  assert.equal(result?.sha256, f.sha256);
  assert.match(result?.evidenceSha256 ?? '', /^[a-f0-9]{64}$/u);
  assert.match(result?.reportSha256 ?? '', /^[a-f0-9]{64}$/u);
});

test('rejects missing, duplicated and unrecognized build records', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  for (const builds of [[], [f.record, f.record], [{...f.record, modelId: 'other'}]]) {
    await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds}));
    await assert.rejects(verifyTvmBuildEvidence(f.path, f.models), /TVM build|TVM WASM/u);
  }
});

test('requires each WASM for every model, including multiple artifacts', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  const models: TvmBuildModel[] = [
    {
      ...f.models[0]!,
      manifestFiles: {
        'model.wasm': {bytes: f.bytes.length, sha256: f.sha256},
        'aux.wasm': {bytes: f.bytes.length, sha256: f.sha256}
      }
    },
    {
      modelId: 'model-b',
      tvmVersion: f.report.tvmVersion,
      manifestFiles: {'model.wasm': {bytes: f.bytes.length, sha256: f.sha256}}
    }
  ];
  await writeFile(join(f.root, 'aux.json'), JSON.stringify({...f.report, artifact: 'aux.wasm'}));
  await writeFile(join(f.root, 'b.json'), JSON.stringify({...f.report, modelId: 'model-b'}));
  const builds = [
    f.record,
    {...f.record, artifact: 'aux.wasm', report: 'aux.json'},
    {...f.record, modelId: 'model-b', report: 'b.json'}
  ];
  await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds}));
  assert.equal((await verifyTvmBuildEvidence(f.path, models)).length, 3);
  await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds: builds.slice(0, 2)}));
  await assert.rejects(verifyTvmBuildEvidence(f.path, models), /Every curated TVM WASM/u);
});

test('rejects a different rebuilt WASM or an inconsistent build report', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  await writeFile(join(f.root, 'rebuilt.wasm'), Buffer.from(f.bytes).fill(0));
  await assert.rejects(verifyTvmBuildEvidence(f.path, f.models), /digest differs/u);
  await writeFile(join(f.root, 'rebuilt.wasm'), f.bytes);
  await writeFile(join(f.root, 'other.wasm'), f.bytes);
  for (const report of [
    {...f.report, evidenceSchema: undefined},
    {...f.report, modelId: 'other'},
    {...f.report, artifact: 'other.wasm'},
    {...f.report, wasm: 'other.wasm'},
    {...f.report, status: 'failed'},
    {...f.report, wasmSha256: '0'.repeat(64)},
    {...f.report, embeddedBuildRoot: true},
    {...f.report, tvmVersion: '0.26.0'}
  ]) {
    await writeFile(join(f.root, 'build.json'), JSON.stringify(report));
    await assert.rejects(verifyTvmBuildEvidence(f.path, f.models), /TVM build|TVM WASM/u);
  }
});

test('rejects a package file or hardlink as the independent build', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  const source = join(f.root, 'source');
  const packaged = join(source, 'model.wasm');
  await mkdir(source);
  await writeFile(packaged, f.bytes);
  const models = [{...f.models[0]!, sourceArtifacts: {'model.wasm': packaged}}];
  await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds: [{...f.record, wasm: 'source/model.wasm'}]}));
  await writeFile(join(f.root, 'build.json'), JSON.stringify({...f.report, wasm: 'source/model.wasm'}));
  await assert.rejects(verifyTvmBuildEvidence(f.path, models, [source]), /outside the source/u);
  await rm(join(f.root, 'rebuilt.wasm'));
  await link(packaged, join(f.root, 'rebuilt.wasm'));
  await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds: [f.record]}));
  await writeFile(join(f.root, 'build.json'), JSON.stringify(f.report));
  await assert.rejects(verifyTvmBuildEvidence(f.path, models, [source]), /packaged source file/u);

  const installed = join(f.root, 'installed');
  await mkdir(installed);
  const installedArtifact = join(installed, 'model.wasm');
  await writeFile(installedArtifact, f.bytes);
  await rm(join(f.root, 'rebuilt.wasm'));
  await link(installedArtifact, join(f.root, 'rebuilt.wasm'));
  await assert.rejects(verifyTvmBuildEvidence(f.path, f.models, [source, installed]), /packaged source file/u);
});

test('includes evidence and report digests for detecting changes between checks', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  const [before] = await verifyTvmBuildEvidence(f.path, f.models);
  await writeFile(join(f.root, 'build.json'), JSON.stringify({...f.report, additional: true}));
  const [afterReport] = await verifyTvmBuildEvidence(f.path, f.models);
  assert.notEqual(before?.reportSha256, afterReport?.reportSha256);
  await writeFile(f.path, JSON.stringify({schemaVersion: 1, builds: [f.record], additional: true}));
  const [afterEvidence] = await verifyTvmBuildEvidence(f.path, f.models);
  assert.notEqual(afterReport?.evidenceSha256, afterEvidence?.evidenceSha256);
});

test('resolves each curated TVM pin from its hash-bound provenance rather than the asset manifest', async () => {
  const {loadTvmPin} = await import('./tvm-provenance-pin.mjs');
  const root = join(import.meta.dirname, '../..');
  const ids = [
    'kanana-2-v-decide-3b-2611',
    'mapika-decider-2b-v12',
    'strands-decider-2b-qwen3.5-v1-2610',
    'strands-decider-e2b-gemma4-v1-2610',
    'strands-decider-e2b-gemma4-v2-2611',
    'strands-decider-e4b-gemma4-v2-2611'
  ];
  for (const id of ids)
    assert.deepEqual(await loadTvmPin(root, id), {
      tvmVersion: '0.27.0.post1',
      tvmSourceRevision: '7b5acb32bd271342a24130f4ef439ff6c2e52c6c'
    });
  await assert.rejects(loadTvmPin(root, 'unrecorded-model'), /provenance/u);
});

test('requires version and unpatched source evidence from each conversion format', async () => {
  const {extractTvmPin} = await import('./tvm-provenance-pin.mjs');
  const revision = '7b5acb32bd271342a24130f4ef439ff6c2e52c6c';
  const expected = {tvmVersion: '0.27.0.post1', tvmSourceRevision: revision};
  const e4bV1 = {tvm: {version: expected.tvmVersion, revision, sourceChanges: []}};
  assert.deepEqual(await extractTvmPin('strands-decider-e4b-gemma4-v1-2610', e4bV1, async () => ({})), expected);
  await assert.rejects(
    extractTvmPin(
      'strands-decider-e4b-gemma4-v1-2610',
      {tvm: {...e4bV1.tvm, sourceChanges: ['patched']}},
      async () => ({})
    ),
    /changes are not empty/u
  );
  await assert.rejects(
    extractTvmPin('strands-decider-e4b-gemma4-v1-2610', {tvm: {...e4bV1.tvm, version: undefined}}, async () => ({})),
    /version/u
  );
  await assert.rejects(
    extractTvmPin('strands-decider-e4b-gemma4-v1-2610', {tvm: {...e4bV1.tvm, revision: undefined}}, async () => ({})),
    /revision/u
  );
  await assert.rejects(
    extractTvmPin(
      'strands-decider-e4b-gemma4-v1-2610',
      {tvm: {...e4bV1.tvm, sourceChanges: undefined}},
      async () => ({})
    ),
    /changes are not empty/u
  );
  const report = {
    tvmVersion: expected.tvmVersion,
    buildEnvironment: {
      nativeTvm: {
        source: {revision, patches: []},
        pythonPackage: {version: expected.tvmVersion}
      }
    }
  };
  const readReference = async (ref: unknown) => {
    assert.equal(ref, 'pinned-report');
    return report;
  };
  const versioned = {nativeBuild: 'pinned-report', nativeReplay: 'pinned-report'};
  assert.deepEqual(await extractTvmPin('strands-decider-e2b-gemma4-v2-2611', versioned, readReference), expected);
  await assert.rejects(
    extractTvmPin('strands-decider-e2b-gemma4-v2-2611', {...versioned, nativeReplay: undefined}, readReference)
  );
  const patched = {
    ...report,
    buildEnvironment: {nativeTvm: {...report.buildEnvironment.nativeTvm, source: {revision, patches: ['patched']}}}
  };
  await assert.rejects(
    extractTvmPin('strands-decider-e2b-gemma4-v2-2611', versioned, async () => patched),
    /patched/u
  );
  const mismatched = {
    ...report,
    buildEnvironment: {nativeTvm: {...report.buildEnvironment.nativeTvm, pythonPackage: {version: '0.26.0'}}}
  };
  await assert.rejects(
    extractTvmPin('strands-decider-e2b-gemma4-v2-2611', versioned, async () => mismatched),
    /versions disagree/u
  );
  await assert.rejects(
    extractTvmPin('strands-decider-e2b-gemma4-v1-2610', {tvmCommit: revision}, readReference),
    /version/u
  );
  await assert.rejects(
    extractTvmPin('strands-decider-e4b-gemma4-v2-2611', {tvmRevision: '0'.repeat(40)}, readReference),
    /revision/u
  );
});

test('rejects an absent, patched or wrong-version compiler in an otherwise successful report', async (t) => {
  const f = await fixture();
  t.after(() => rm(f.root, {recursive: true, force: true}));
  const revision = 'a'.repeat(40);
  const models = [{...f.models[0]!, tvmSourceRevision: revision}];
  const good = {
    ...f.report,
    buildEnvironment: {
      nativeTvm: {
        source: {revision, patches: []},
        pythonPackage: {version: f.report.tvmVersion}
      }
    }
  };
  await writeFile(join(f.root, 'build.json'), JSON.stringify(good));
  assert.equal((await verifyTvmBuildEvidence(f.path, models)).length, 1);
  for (const nativeTvm of [
    undefined,
    {...good.buildEnvironment.nativeTvm, source: {revision: 'b'.repeat(40), patches: []}},
    {...good.buildEnvironment.nativeTvm, source: {revision, patches: ['patch']}},
    {...good.buildEnvironment.nativeTvm, pythonPackage: {version: '0.26.0'}}
  ]) {
    await writeFile(join(f.root, 'build.json'), JSON.stringify({...good, buildEnvironment: {nativeTvm}}));
    await assert.rejects(verifyTvmBuildEvidence(f.path, models));
  }
});

test('rejects altered or missing hash-linked compiler provenance files', async (t) => {
  const {loadTvmPin} = await import('./tvm-provenance-pin.mjs');
  const source = join(import.meta.dirname, '../..');
  const root = await mkdtemp(join(tmpdir(), 'tvm-provenance-pin-'));
  t.after(() => rm(root, {recursive: true, force: true}));
  const files = [
    'packages/web-decision/src/catalog/model-provenance.json',
    'packages/web-decision/src/catalog/provenance/strands-decider-2b-qwen3.5-v1-2610.json',
    'packages/web-decision/src/catalog/provenance/qwen35-conversion.json'
  ];
  for (const path of files) {
    const dest = join(root, path);
    await mkdir(join(dest, '..'), {recursive: true});
    await writeFile(dest, await readFile(join(source, path)));
  }
  const id = 'strands-decider-2b-qwen3.5-v1-2610';
  assert.equal((await loadTvmPin(root, id)).tvmVersion, '0.27.0.post1');
  const toolchain = join(root, files[2]!);
  await writeFile(toolchain, '{}');
  await assert.rejects(loadTvmPin(root, id), /bytes differ/u);
  await rm(toolchain);
  await assert.rejects(loadTvmPin(root, id), {code: 'ENOENT'});
});

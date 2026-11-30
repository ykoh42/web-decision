import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {MODEL_CATALOG, MODEL_CATALOG_BY_ID, MODEL_IDS} from '../src/catalog/index.generated.ts';
import type {ModelArtifactLock} from '../src/catalog/types.generated.js';
import modelProvenance from '../src/catalog/model-provenance.json' with {type: 'json'};
import {
  APPROVED_MODEL_IDS,
  MODEL_CATALOG as PUBLIC_MODEL_CATALOG,
  MODEL_CATALOG_BY_ID as PUBLIC_MODEL_CATALOG_BY_ID
} from '../src/catalog/public-catalog.generated.ts';
import {APPROVED_ADAPTER_LOADERS} from '../src/catalog/public-adapters.generated.ts';
import {getModelRegistration} from '../src/model-registry.js';
import {
  createDirectKev06ArtifactLockFromDirectory,
  createModelArtifactLock,
  validateSpec
} from '../scripts/build-model-catalog.mts';
import {DIRECT_KEV06_BASE, DIRECT_KEV06_CHECKPOINT} from '../src/kev06/direct-contract.js';

const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const packageFile = (relativePath: string): string => path.join(packageRoot, relativePath);

function sha256(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex');
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(
    Object.keys(value)
      .sort()
      .map((key) => [key, canonical((value as Record<string, unknown>)[key])])
  );
}

test('catalog retains pinned TVM descriptors including Gemma', () => {
  assert.deepEqual(MODEL_IDS, [
    'kanana-2-v-decide-3b-2611',
    'strands-decider-2b-qwen3.5-v1-2610',
    'mapika-decider-2b-v12',
    'strands-decider-e2b-gemma4-v2-2611',
    'strands-decider-e2b-gemma4-v1-2610',
    'strands-decider-e4b-gemma4-v2-2611',
    'strands-decider-e4b-gemma4-v1-2610'
  ]);
  assert.equal(MODEL_CATALOG.length, 7);

  const kanana = MODEL_CATALOG_BY_ID['kanana-2-v-decide-3b-2611'];
  assert.equal(kanana, MODEL_CATALOG[0]);
  assert.equal(kanana.description.adapter, 'kanana');
  assert.equal(kanana.description.backend.name, 'tvm-webgpu');
  assert.equal(kanana.description.backend.requiredLimits.maxBufferSize, 656_670_720);
  assert.equal(kanana.description.backend.requiredLimits.maxStorageBufferBindingSize, 656_670_720);
  assert.equal(kanana.description.checkpoint.revision, '12820d654ed9789a0f7f48daeee1703c3483c464');
  assert.equal(kanana.description.features.textChoice.status, 'implemented');
  assert.equal(kanana.description.features.imageChoice?.status, 'implemented');
  assert.deepEqual(kanana.description.features.imageChoice?.limits, [
    {
      resource: 'images',
      scope: 'request',
      max: 10,
      description: 'Pinned model-card maximum across images in state messages and the images field.'
    }
  ]);
  const kananaVerification = kanana.description.verification;
  assert.equal(kananaVerification.currentBundleGpu, 'see-release-evidence');
  assert.equal(kananaVerification.priorBundleGpu, 'verified-m4-pro-chromium-157');
  assert.match(kananaVerification.priorEvidence ?? '', /0\.4\.0 archive .*5f4302a2/u);
  assert.match(kananaVerification.priorEvidence ?? '', /0\.8\.0 archive .*69574de1/u);
  assert.deepEqual(
    PUBLIC_MODEL_CATALOG_BY_ID['kanana-2-v-decide-3b-2611'].description.verification,
    kananaVerification
  );
  assert.equal(Object.hasOwn(kanana, 'model'), false);
  assert.equal(Object.hasOwn(kanana.description, 'model'), false);
  assert.equal(Object.hasOwn(kanana.description.assets, 'assetsUrl'), false);
  assert.equal(Object.hasOwn(kanana.description.assets, 'manifestSha256'), true);

  const qwen = MODEL_CATALOG_BY_ID['strands-decider-2b-qwen3.5-v1-2610'];
  assert.equal(qwen, MODEL_CATALOG[1]);
  assert.equal(qwen.description.adapter, 'strands-qwen35');
  assert.equal(qwen.description.backend.name, 'tvm-webgpu');
  assert.deepEqual(qwen.description.backend.requiredLimits, {
    maxBufferSize: 1_073_741_824,
    maxStorageBufferBindingSize: 1_073_741_824,
    maxComputeWorkgroupStorageSize: 8_192
  });
  assert.equal(qwen.description.checkpoint.repository, 'StrandsAgents/strands-decider-2B-qwen3.5-v1-2610');
  assert.equal(
    qwen.description.verification.currentBundleGpu,
    qwen.artifacts.manifest.experimental ? 'not-revalidated' : 'see-release-evidence'
  );
  assert.deepEqual(qwen.description.features.imageChoice?.limits, [
    {
      resource: 'images',
      scope: 'request',
      defaultMax: 4,
      description:
        "Defaults to 4 images per request; systemOne's maxImages option can set a different limit. The PIL processor has no separate fixed image-count ceiling."
    }
  ]);
  assert.equal(Object.hasOwn(qwen.description.features.imageChoice?.limits?.[0] ?? {}, 'max'), false);
  assert.equal(Object.hasOwn(qwen.description.assets, 'assetsUrl'), false);

  const mapika = MODEL_CATALOG_BY_ID['mapika-decider-2b-v12'];
  assert.equal(mapika, MODEL_CATALOG[2]);
  assert.equal(mapika.description.adapter, 'mapika2b');
  assert.equal(mapika.description.checkpoint.revision, '7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3');
  assert.equal(mapika.description.verification.currentBundleGpu, 'see-release-evidence');
  assert.equal((APPROVED_MODEL_IDS as readonly string[]).includes(mapika.modelId), true);

  const gemma = MODEL_CATALOG_BY_ID['strands-decider-e2b-gemma4-v2-2611'];
  assert.equal(gemma, MODEL_CATALOG[3]);
  assert.equal(gemma.description.backend.name, 'tvm-webgpu');
  assert.equal(gemma.description.features.imageChoice?.status, 'implemented');
  assert.equal(gemma.artifacts.manifest.experimental, false);
  const gemmaV1 = MODEL_CATALOG_BY_ID['strands-decider-e2b-gemma4-v1-2610'];
  assert.equal(gemmaV1, MODEL_CATALOG[4]);
  assert.equal(gemmaV1.description.adapter, 'strands-gemma4-v1');
  assert.equal(gemmaV1.description.backend.name, 'tvm-webgpu');
  assert.equal(gemmaV1.description.features.imageChoice?.status, 'not-implemented');
  const tokenLimit = gemmaV1.description.features.textChoice.limits.find(({resource}) => resource === 'tokens');
  assert.equal(tokenLimit?.defaultMax, 4096);
  assert.equal(tokenLimit?.max, 131072);
  assert.equal(gemmaV1.artifacts.manifest.experimental, false);
  assert.equal(
    gemmaV1.artifacts.manifest.files['graph.wasm']?.sha256,
    '7a1a2f32f080011334f628714de8dbc69c6fc46b660c16c78737998b008cff3c'
  );

  const gemmaProvenance = modelProvenance.models.find(({modelId}) => modelId === gemma.modelId);
  assert.equal(
    (APPROVED_MODEL_IDS as readonly string[]).includes(gemma.modelId),
    gemmaProvenance?.status === 'verified'
  );
  const e4b = MODEL_CATALOG_BY_ID['strands-decider-e4b-gemma4-v2-2611'];
  assert.equal(e4b, MODEL_CATALOG[5]);
  assert.equal(e4b.description.backend.name, 'tvm-webgpu');
  assert.equal(e4b.description.backend.requiresNonFallbackAdapter, true);
  assert.equal(e4b.description.checkpoint.revision, '1717bca732ba4ef8c8c531fbc9875fafaf858811');
  assert.equal(e4b.description.features.imageChoice?.status, 'implemented');
  assert.equal(e4b.description.verification.currentBundleGpu, 'see-release-evidence');
  assert.ok(e4b.artifacts.manifest.files['gemma4-v2-e4b.json']);
  const pendingE4bV1 = MODEL_CATALOG_BY_ID['strands-decider-e4b-gemma4-v1-2610'];
  assert.equal(pendingE4bV1.artifacts.manifest.experimental, true);
  assert.equal(pendingE4bV1.description.checkpoint.revision, '1344d44397c457f3be34b8ff15c593b41248c6bf');
  assert.equal((APPROVED_MODEL_IDS as readonly string[]).includes(pendingE4bV1.modelId), false);
});

test('public generated catalog and model ID type include verified models only', async () => {
  const approvedIds = modelProvenance.models.filter(({status}) => status === 'verified').map(({modelId}) => modelId);
  assert.deepEqual(APPROVED_MODEL_IDS, approvedIds);
  assert.deepEqual(
    PUBLIC_MODEL_CATALOG.map(({modelId}) => modelId),
    approvedIds
  );
  assert.deepEqual(Object.keys(PUBLIC_MODEL_CATALOG_BY_ID), approvedIds);
  assert.ok(approvedIds.includes('kanana-2-v-decide-3b-2611'));
  assert.deepEqual(
    Object.keys(APPROVED_ADAPTER_LOADERS).sort(),
    [...new Set(PUBLIC_MODEL_CATALOG.map(({description}) => description.adapter))].sort()
  );

  const publicTypeFile = await readFile(packageFile('src/curated/public-model-id.generated.d.ts'), 'utf8');
  assert.match(publicTypeFile, /^export type PublicModelId =/u);
  assert.deepEqual(
    [...publicTypeFile.matchAll(/'([^']+)'/gu)].map((match) => match[1]),
    approvedIds
  );
});

test('catalog rejects empty, duplicate, non-TVM, and unimplemented adapter entries', async () => {
  const spec = JSON.parse(await readFile(packageFile('src/catalog/model-spec.json'), 'utf8'));
  const [model] = spec.models;

  assert.deepEqual(
    validateSpec(spec).map((entry) => entry.modelId),
    MODEL_IDS
  );
  assert.throws(() => validateSpec({...spec, models: []}), /at least one curated model/u);
  assert.throws(() => validateSpec({...spec, models: [model, model]}), /modelIds must be unique/u);
  assert.throws(
    () =>
      validateSpec({
        ...spec,
        models: [
          {
            ...model,
            description: {...model.description, backend: {...model.description.backend, name: 'unsupported-backend'}}
          }
        ]
      }),
    /must use TVM WebGPU/u
  );
  await assert.rejects(
    createModelArtifactLock({
      ...model,
      description: {...model.description, adapter: 'unregistered-adapter'}
    }),
    /No artifact recipe/u
  );
  assert.throws(
    () =>
      validateSpec({
        ...spec,
        models: [
          {
            ...model,
            description: {
              ...model.description,
              assets: {...model.description.assets, directArtifactRoot: ''}
            }
          }
        ]
      }),
    /Direct artifact roots are Kev-only/u
  );
});

test('direct Kev recipe locks a manifest-only remote package and rejects malformed or tampered input', async () => {
  const spec = JSON.parse(await readFile(packageFile('src/catalog/model-spec.json'), 'utf8'));
  const {model: _legacyModelId, ...kevDescription} = structuredClone(
    getModelRegistration('kev-0.6b-q4f16').description
  );
  const sourceAssets = Object.fromEntries(
    Object.entries(kevDescription.assets).filter(
      ([key]) => !['manifestSha256', 'wasmSha256', 'sourceDataSha256', 'requiredFiles'].includes(key)
    )
  );
  const sourceModel = {
    modelId: 'kev-0.6b-q4f16',
    description: {adapter: 'kev06', ...kevDescription, assets: sourceAssets}
  };
  const artifactUpstreams = [
    {
      role: 'base-config',
      repository: DIRECT_KEV06_BASE.repository,
      revision: DIRECT_KEV06_BASE.revision,
      sourcePath: 'config.json',
      sourceBytes: 727,
      sourceSha256: '504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59'
    }
  ];
  const directModel = {
    ...sourceModel,
    artifactUpstreams,
    description: {
      ...sourceModel.description,
      checkpoint: {...DIRECT_KEV06_CHECKPOINT},
      assets: {
        ...sourceModel.description.assets,
        directArtifactRoot: 'https://assets.example.test/kev-0.6b-q4f16/'
      }
    }
  };
  const fixtureDirectory = await mkdtemp(packageFile('test/fixtures/.direct-kev-package-'));
  const manifestFixturePath = path.resolve(
    packageRoot,
    '../../tools/kev-converter/reports/direct-tvm-q4-webgpu-manifest-r4.json'
  );
  const manifestBytes = await readFile(manifestFixturePath);
  const manifestFixture = JSON.parse(manifestBytes.toString('utf8'));
  const canonicalBytes = Buffer.from(JSON.stringify(canonical(manifestFixture)) + '\n');

  try {
    assert.deepEqual(validateSpec({...spec, models: [directModel]}), [directModel]);
    const {artifactUpstreams: _artifactUpstreams, ...unpinnedModel} = directModel;
    assert.throws(() => validateSpec({...spec, models: [unpinnedModel]}), /must pin its conversion inputs/u);
    await assert.rejects(
      createDirectKev06ArtifactLockFromDirectory(directModel, path.resolve(packageRoot, '..')),
      /inside the web-decision package/u
    );
    await writeFile(path.join(fixtureDirectory, 'manifest.json'), manifestBytes);
    const lock = await createDirectKev06ArtifactLockFromDirectory(directModel, fixtureDirectory);

    assert.match(lock.manifest.sourcePath, /^test\/fixtures\/.direct-kev-package-[^/]+\/manifest\.json$/u);
    assert.equal(lock.manifest.rawSha256, sha256(manifestBytes));
    assert.equal(lock.manifest.canonicalSha256, sha256(canonicalBytes));
    assert.equal(lock.manifest.canonicalBytes, canonicalBytes.byteLength);
    assert.equal(lock.manifest.experimental, true);
    assert.deepEqual(lock.manifest.files, manifestFixture.files);
    assert.deepEqual(lock.bundledRuntimeFiles, []);
    assert.equal(lock.upstream, undefined);
    assert.deepEqual(lock.upstreams, artifactUpstreams);
    assert.deepEqual(Object.keys(lock.manifest.files), Object.keys(manifestFixture.files));

    const tamperedManifest = {
      ...manifestFixture,
      files: {...manifestFixture.files, 'model.wasm': {...manifestFixture.files['model.wasm'], sha256: '0'.repeat(64)}}
    };
    await writeFile(path.join(fixtureDirectory, 'manifest.json'), JSON.stringify(tamperedManifest));
    await assert.rejects(
      createDirectKev06ArtifactLockFromDirectory(directModel, fixtureDirectory),
      /manifest does not match the verified experimental build/u
    );

    const unsafeManifest = {
      ...manifestFixture,
      files: {...manifestFixture.files, '../outside.bin': {bytes: 1, sha256: 'a'.repeat(64)}}
    };
    const unsafeCanonicalSha = sha256(Buffer.from(JSON.stringify(canonical(unsafeManifest)) + '\n'));
    await writeFile(path.join(fixtureDirectory, 'manifest.json'), JSON.stringify(unsafeManifest));
    await assert.rejects(
      createDirectKev06ArtifactLockFromDirectory(directModel, fixtureDirectory, unsafeCanonicalSha),
      /unsafe file path/u
    );

    const malformedManifest = {
      ...manifestFixture,
      files: {...manifestFixture.files, 'model.wasm': {...manifestFixture.files['model.wasm'], bytes: '4041060'}}
    };
    const malformedCanonicalSha = sha256(Buffer.from(JSON.stringify(canonical(malformedManifest)) + '\n'));
    await writeFile(path.join(fixtureDirectory, 'manifest.json'), JSON.stringify(malformedManifest));
    await assert.rejects(
      createDirectKev06ArtifactLockFromDirectory(directModel, fixtureDirectory, malformedCanonicalSha),
      /Invalid direct Kev asset metadata/u
    );

    await writeFile(path.join(fixtureDirectory, 'manifest.json'), manifestBytes);
    await writeFile(path.join(fixtureDirectory, 'undeclared.txt'), 'fixture-only file\n');
    await assert.rejects(createDirectKev06ArtifactLockFromDirectory(directModel, fixtureDirectory), /undeclared file/u);
  } finally {
    await rm(fixtureDirectory, {recursive: true, force: true});
  }
});

async function assertQwenSourceLock(lock: ModelArtifactLock) {
  assert.equal(lock.manifest.experimental, false);
  assert.deepEqual(
    lock.upstreams?.map(({role}) => role),
    ['base', 'lora', 'head']
  );
  const wordManifest = JSON.parse(
    await readFile(packageFile('assets/qwen35/pinned-word-assets-manifest.json'), 'utf8')
  );
  const sourceInventory = JSON.parse(await readFile(packageFile('assets/qwen35/source-range-inventory.json'), 'utf8'));
  assert.equal(
    sourceInventory.wordManifestSha256,
    sha256(await readFile(packageFile('assets/qwen35/pinned-word-assets-manifest.json')))
  );
  for (const upstream of lock.upstreams ?? []) {
    const source = wordManifest.assets[upstream.role].source;
    assert.equal(source.repository, upstream.repository);
    assert.equal(source.revision, upstream.revision);
    assert.equal(source.file, upstream.sourcePath);
    assert.equal(source.bytes, upstream.sourceBytes);
    assert.equal(source.sha256, upstream.sourceSha256);
    const rangeSource = sourceInventory.assets[upstream.role].source;
    for (const key of ['repository', 'revision', 'file', 'bytes', 'sha256'])
      assert.equal(rangeSource[key], source[key]);
  }
}

test('artifact locks hash packaged manifests, runtime files, and model ranges', async () => {
  const lockFile = JSON.parse(await readFile(packageFile('src/catalog/artifacts.lock.json'), 'utf8'));
  assert.deepEqual(Object.keys(lockFile.byModelId), MODEL_IDS);
  for (const entry of MODEL_CATALOG) {
    const lock = entry.artifacts;
    const manifestBytes = await readFile(packageFile(lock.manifest.sourcePath));
    const manifest = JSON.parse(manifestBytes.toString('utf8'));
    const canonicalManifest = Buffer.from(JSON.stringify(canonical(manifest)) + '\n');

    if (entry.modelId === 'kanana-2-v-decide-3b-2611') {
      assert.equal(manifest.modifications.modifiedBy, 'web-decision');
      assert.match(manifest.modifications.description, /generated TVM WebGPU modules/u);
      assert.deepEqual(manifest.modifications.files, Object.keys(manifest.files));
    }

    assert.equal(lock.manifest.rawSha256, sha256(manifestBytes));
    assert.equal(lock.manifest.canonicalSha256, sha256(canonicalManifest));
    assert.equal(entry.description.assets.manifestSha256, lock.manifest.canonicalSha256);
    assert.deepEqual(entry.description.assets.requiredFiles, ['manifest.json', ...Object.keys(manifest.files)]);
    assert.deepEqual(lock.manifest.files, manifest.files);
    assert.deepEqual(lockFile.byModelId[entry.modelId], lock);
    assert.equal(Object.hasOwn(lock, 'priorHardwareEvidence'), false);

    for (const artifact of lock.bundledRuntimeFiles) {
      const bytes = await readFile(packageFile(artifact.sourcePath));
      assert.equal(artifact.bytes, bytes.byteLength);
      assert.equal(artifact.sha256, sha256(bytes));
      assert.equal(artifact.sha256, lock.manifest.files[artifact.manifestName]!.sha256);
    }

    if (lock.upstream?.shardMapPath) {
      const mapBytes = await readFile(packageFile(lock.upstream.shardMapPath));
      assert.equal(lock.upstream.shardMapSha256, sha256(mapBytes));
    }
    if (lock.upstream?.rangeManifestPath) {
      const rangeBytes = await readFile(packageFile(lock.upstream.rangeManifestPath));
      assert.equal(lock.upstream.rangeManifestSha256, sha256(rangeBytes));
    }
    if (entry.modelId === 'strands-decider-2b-qwen3.5-v1-2610') await assertQwenSourceLock(lock);
  }
});

test('generated files are deterministic and the ModelId union follows the curated spec', async () => {
  const typeFile = await readFile(packageFile('src/catalog/types.generated.d.ts'), 'utf8');
  const idUnion = /^export type ModelId =([^;]+);/mu.exec(typeFile)?.[1];
  assert.ok(idUnion);
  assert.deepEqual(
    [...idUnion.matchAll(/'([^']+)'/gu)].map((match) => match[1]),
    MODEL_IDS
  );
  const expectedTuple =
    'export type ModelIdTuple = readonly [' + MODEL_IDS.map((modelId) => "'" + modelId + "'").join(', ') + '];';
  assert.ok(typeFile.replace(/\s+/g, '').includes(expectedTuple.replace(/\s+/g, '')));
  const adapterIds = [...new Set(MODEL_CATALOG.map(({description}) => description.adapter))];
  const adapterUnion = /^export type ModelAdapterId =([^;]+);/mu.exec(typeFile)?.[1];
  assert.ok(adapterUnion);
  assert.deepEqual(
    [...adapterUnion.matchAll(/'([^']+)'/gu)].map((match) => match[1]),
    adapterIds
  );
  assert.equal(typeFile.includes("from '../index.js'"), false);
  execFileSync(process.execPath, ['--import', 'tsx', 'scripts/build-model-catalog.mts', '--check'], {
    cwd: packageRoot,
    stdio: 'pipe'
  });
});

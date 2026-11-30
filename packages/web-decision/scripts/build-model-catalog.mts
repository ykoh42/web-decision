import {createHash} from 'node:crypto';
import {execFile} from 'node:child_process';
import {lstat, mkdtemp, readdir, readFile, realpath, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import type {ModelArtifactLock} from '../src/catalog/types.generated.js';
import {
  MODEL_PROVENANCE_EVIDENCE_ROOT,
  MODEL_PROVENANCE_MANIFEST_SHA256,
  validateModelProvenance
} from '../../../scripts/ci/model-provenance.ts';
import {KEV06_MANIFEST_SHA256} from '../src/kev06/contract.js';
import {
  DIRECT_KEV06_BASE,
  DIRECT_KEV06_CHECKPOINT,
  DIRECT_KEV06_PARAMETER_COUNT,
  readDirectKev06ManifestResponse
} from '../src/kev06/direct-contract.js';
import {KANANA_MODEL_ID, KANANA_REPOSITORY, KANANA_REVISION} from '../src/kanana/contract.mjs';
import {KANANA_SAFETENSORS_SPEC} from '../src/kanana/safetensors-spec.mjs';
import {E4B_V1_STATIC} from '../src/strands/gemma4-v1-e4b-assets.mjs';
import {
  EXPERIMENTAL_KEV_UPSTREAM_MAP_SHA256,
  EXPERIMENTAL_KEV_UPSTREAM_REPOSITORY,
  EXPERIMENTAL_KEV_UPSTREAM_REVISION,
  EXPERIMENTAL_KEV_UPSTREAM_SOURCE_BYTES,
  EXPERIMENTAL_KEV_UPSTREAM_SOURCE_PATH,
  EXPERIMENTAL_KEV_UPSTREAM_SOURCE_SHA256
} from '../src/kev06/upstream-contract.js';

type CuratedModel = {
  readonly modelId: string;
  readonly artifactUpstreams?: readonly DirectKevUpstream[];
  readonly description: {
    readonly adapter: string;
    readonly assets: CuratedAssets;
    readonly features: object;
    readonly checkpoint: Readonly<{repository: string; revision: string; weightSha256?: string}>;
    readonly licenses: Readonly<Record<string, string>>;
    readonly precision: string;
    readonly backend: CuratedBackend;
    readonly verification?: object;
    readonly [key: string]: unknown;
  };
};

interface CuratedBackend {
  readonly name: string;
  readonly requiredFeatures?: readonly string[];
  readonly requiredLimits?: Readonly<Record<string, number>> | undefined;
  readonly requiresNonFallbackAdapter?: boolean;
  readonly [key: string]: unknown;
}

interface CuratedAssets {
  readonly integrity?: string;
  readonly manifestSha256?: string;
  readonly location?: string;
  readonly directArtifactRoot?: string;
  readonly requiredFiles?: readonly string[];
  readonly additionalFiles?: string;
  readonly [key: string]: unknown;
}

interface ManifestFile {
  readonly sha256: string;
  readonly bytes: number;
}

interface DirectKevUpstream {
  readonly role: string;
  readonly repository: string;
  readonly revision: string;
  readonly sourcePath: string;
  readonly sourceBytes: number;
  readonly sourceSha256: string;
}

type DirectModelArtifactLock = ModelArtifactLock & {
  readonly upstreams: readonly DirectKevUpstream[];
};

type CatalogArtifactLock = ModelArtifactLock & {
  readonly upstreams?: readonly DirectKevUpstream[];
};

interface KevManifest {
  readonly model: string;
  readonly backend: string;
  readonly checkpoint: Readonly<{repository: string; revision: string; weightSha256: string}>;
  readonly experimental: boolean;
  readonly files: Readonly<Record<string, ManifestFile>>;
}

interface DirectKevManifest {
  readonly model: string;
  readonly backend: string;
  readonly experimental: boolean;
  readonly files: Readonly<Record<string, ManifestFile>>;
  readonly formatVersion: number;
  readonly maxStateTokens: number;
  readonly maxBranchTokens: number;
  readonly parameterCount: number;
  readonly checkpoint: Readonly<{repository: string; revision: string}>;
  readonly base: Readonly<{repository: string; revision: string}>;
}

interface ArtifactLockFile {
  readonly schemaVersion: 1;
  readonly byModelId: Readonly<Record<string, CatalogArtifactLock>>;
}

interface JsonFile {
  readonly bytes: Buffer;
  readonly value: unknown;
}

interface CatalogGenerationOptions {
  readonly directKevArtifactDirectory?: string;
}

const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const repositoryRoot = path.resolve(packageRoot, '../..');
const execFileAsync = promisify(execFile);
const catalogRoot = path.join(packageRoot, 'src/catalog');
const specPath = path.join(catalogRoot, 'model-spec.json');
const manifestPath = 'assets/kev06-stable/manifest.json';
const directKevArtifactDirectory = path.join(packageRoot, 'assets/kev06-direct');
const directKevManifestSha256 = '78988880bd42241c01729bed42c768b81a0cbc48d51e45de64845c64ea18b93a';
const mapPath = 'assets/experimental-kev-upstream/source-shard-map.json';
const bundledFiles: readonly (readonly [string, string])[] = [
  ['model.wasm', 'assets/kev06-stable/model.wasm'],
  ['tokenizer.json', 'assets/experimental-kev-upstream/tokenizer.json'],
  ['tokenizer_config.json', 'assets/experimental-kev-upstream/tokenizer_config.json'],
  ['model_config.json', 'assets/experimental-kev-upstream/model_config.json'],
  ['weights/tensor-cache.json', 'assets/experimental-kev-upstream/weights/tensor-cache.json']
];
const kananaManifestPath = 'assets/kanana/manifest.json';
const qwen35ManifestPath = 'assets/qwen35/manifest.json';
const qwen35Repository = 'StrandsAgents/strands-decider-2B-qwen3.5-v1-2610';
const qwen35Revision = '216d1ccb46a9e9b036eb9187b248db98480f77d4';
const qwen35ModelId = 'strands-decider-2b-qwen3.5-v1-2610';
const mapika2bModelId = 'mapika-decider-2b-v12';
const mapika2bRepository = 'Mapika/decider-2b';
const mapika2bRevision = '7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3';
const mapika2bManifestPath = 'assets/mapika2b/manifest.json';
const mapika2bManifestSha256 = 'da2f6c24bfa545d92b7658081913e47b39ad7cfaee5880c84f411fed0b7de561';
const mapika2bFiles = [
  'text.wasm',
  'text-bindings.json',
  'source-inventory.json',
  'vision/fixture.json',
  'vision/weight-bindings.json',
  'vision/qwen35-dynamic-vision.webgpu.wasm'
] as const;
const qwen35Files = [
  'pinned-word-assets-manifest.json',
  'source-range-inventory.json',
  'r19/manifest.json',
  'r19/fixture.json',
  'r19/weight-bindings.json',
  'r19/qwen35-text-pointer.webgpu.wasm',
  'vision/fixture.json',
  'vision/weight-bindings.json',
  'vision/qwen35-dynamic-vision.webgpu.wasm'
] as const;

function failUnless(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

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

function canonicalManifestBytes(value: unknown): Buffer {
  const serialized = JSON.stringify(canonical(value));
  failUnless(typeof serialized === 'string', 'Manifest could not be serialized.');
  return Buffer.from(serialized + '\n');
}

function isDirectKevCheckpoint(model: CuratedModel): boolean {
  const checkpoint = model.description.checkpoint;
  return (
    checkpoint.repository === DIRECT_KEV06_CHECKPOINT.repository ||
    checkpoint.revision === DIRECT_KEV06_CHECKPOINT.revision
  );
}

function isHttpsDirectory(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  try {
    const url = new URL(value);
    return (
      url.protocol === 'https:' &&
      url.pathname.endsWith('/') &&
      !url.search &&
      !url.hash &&
      !url.username &&
      !url.password
    );
  } catch {
    return false;
  }
}

function safeManifestPath(value: string): boolean {
  return (
    value.length > 0 &&
    value !== 'manifest.json' &&
    !value.startsWith('/') &&
    !value.includes(':') &&
    !/[\\?#%]/u.test(value) &&
    !containsControlCharacter(value) &&
    value.split('/').every((part) => part !== '' && part !== '.' && part !== '..')
  );
}

function containsControlCharacter(value: string): boolean {
  return Array.from(value).some((character) => {
    const codePoint = character.codePointAt(0) ?? 0;
    return codePoint < 0x20 || codePoint === 0x7f;
  });
}

function isDirectKevUpstream(value: unknown): value is DirectKevUpstream {
  if (!isRecord(value)) return false;
  const keys = Object.keys(value).sort();
  return (
    JSON.stringify(keys) ===
      JSON.stringify(['repository', 'revision', 'role', 'sourceBytes', 'sourcePath', 'sourceSha256']) &&
    typeof value.role === 'string' &&
    /^[a-z0-9][a-z0-9-]*$/u.test(value.role) &&
    typeof value.repository === 'string' &&
    /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/u.test(value.repository) &&
    typeof value.revision === 'string' &&
    /^[0-9a-f]{40}$/u.test(value.revision) &&
    typeof value.sourcePath === 'string' &&
    safeManifestPath(value.sourcePath) &&
    Number.isSafeInteger(value.sourceBytes) &&
    (value.sourceBytes as number) > 0 &&
    typeof value.sourceSha256 === 'string' &&
    /^[0-9a-f]{64}$/u.test(value.sourceSha256)
  );
}

function validateDirectKevUpstreams(value: unknown): readonly DirectKevUpstream[] {
  failUnless(Array.isArray(value) && value.length > 0, 'Direct Kev catalog must pin its conversion inputs.');
  const roles = new Set<string>();
  const sources = new Set<string>();
  for (const candidate of value) {
    failUnless(isDirectKevUpstream(candidate), 'Direct Kev conversion input pin is invalid.');
    const source = [candidate.repository, candidate.revision, candidate.sourcePath].join('\0');
    failUnless(!roles.has(candidate.role), 'Direct Kev conversion input roles must be unique.');
    failUnless(!sources.has(source), 'Direct Kev conversion input sources must be unique.');
    roles.add(candidate.role);
    sources.add(source);
  }
  return value as readonly DirectKevUpstream[];
}

function validatePrivateArtifactUpstreams(model: Record<string, unknown>): void {
  const description = model.description;
  const checkpoint = isRecord(description) ? description.checkpoint : undefined;
  failUnless(
    model.modelId === 'kev-0.6b-q4f16' &&
      isRecord(description) &&
      description.adapter === 'kev06' &&
      isRecord(checkpoint) &&
      checkpoint.repository === DIRECT_KEV06_CHECKPOINT.repository &&
      checkpoint.revision === DIRECT_KEV06_CHECKPOINT.revision,
    'Artifact upstream pins are direct Kev-only.'
  );
  validateDirectKevUpstreams(model.artifactUpstreams);
}

function isDirectKevSpecModel(model: Record<string, unknown>): boolean {
  const description = model.description;
  const checkpoint = isRecord(description) ? description.checkpoint : undefined;
  return (
    isRecord(description) &&
    isRecord(checkpoint) &&
    (checkpoint.repository === DIRECT_KEV06_CHECKPOINT.repository ||
      checkpoint.revision === DIRECT_KEV06_CHECKPOINT.revision)
  );
}

function validateModelPrivateInputs(model: Record<string, unknown>): void {
  if (isDirectKevSpecModel(model)) {
    validatePrivateArtifactUpstreams(model);
    return;
  }
  failUnless(!Object.hasOwn(model, 'artifactUpstreams'), 'Artifact upstream pins are direct Kev-only.');
}

function validateDirectKevManifestFiles(files: unknown): asserts files is Readonly<Record<string, ManifestFile>> {
  failUnless(isRecord(files), 'Direct Kev manifest must contain a file inventory.');
  const names = Object.keys(files).sort();
  failUnless(names.length > 0, 'Direct Kev manifest must contain a file inventory.');
  for (const name of names) {
    failUnless(safeManifestPath(name), 'Direct Kev manifest contains an unsafe file path: ' + name + '.');
    const metadata = files[name];
    const metadataKeys = isRecord(metadata) ? Object.keys(metadata).sort() : [];
    failUnless(
      isRecord(metadata) &&
        JSON.stringify(metadataKeys) === JSON.stringify(['bytes', 'sha256']) &&
        typeof metadata.sha256 === 'string' &&
        /^[0-9a-f]{64}$/u.test(metadata.sha256) &&
        Number.isSafeInteger(metadata.bytes) &&
        (metadata.bytes as number) > 0,
      'Direct Kev manifest file metadata is invalid: ' + name + '.'
    );
  }
}

async function listLocalFiles(directory: string): Promise<string[]> {
  const files: string[] = [];
  const visit = async (current: string, relative: string): Promise<void> => {
    for (const entry of await readdir(current, {withFileTypes: true})) {
      const name = relative ? `${relative}/${entry.name}` : entry.name;
      const fullPath = path.join(current, entry.name);
      if (entry.isSymbolicLink()) throw new Error('Direct Kev package must not contain symbolic links.');
      if (entry.isDirectory()) await visit(fullPath, name);
      else if (entry.isFile()) files.push(name);
      else throw new Error('Direct Kev package contains a non-regular entry: ' + name + '.');
    }
  };
  await visit(directory, '');
  return files.sort();
}

function validateDirectKevModel(model: CuratedModel): readonly DirectKevUpstream[] {
  failUnless(model.modelId === 'kev-0.6b-q4f16', 'Direct Kev package model ID differs from the curated model.');
  failUnless(model.description.adapter === 'kev06', 'Direct Kev package requires the Kev adapter.');
  failUnless(
    model.description.checkpoint.repository === DIRECT_KEV06_CHECKPOINT.repository &&
      model.description.checkpoint.revision === DIRECT_KEV06_CHECKPOINT.revision,
    'Direct Kev catalog checkpoint differs from the direct source pin.'
  );
  return validateDirectKevUpstreams(model.artifactUpstreams);
}

function validateDirectKevManifestMetadata(model: CuratedModel, manifest: DirectKevManifest): void {
  failUnless(typeof manifest.experimental === 'boolean', 'Direct Kev manifest must preserve its experimental flag.');
  failUnless(manifest.model === model.modelId, 'Direct Kev manifest model differs from the curated model.');
  failUnless(
    manifest.backend === model.description.backend.name,
    'Direct Kev manifest backend differs from the catalog.'
  );
  failUnless(
    manifest.parameterCount === DIRECT_KEV06_PARAMETER_COUNT,
    'Direct Kev parameter count differs from its pin.'
  );
  failUnless(
    manifest.checkpoint.repository === model.description.checkpoint.repository &&
      manifest.checkpoint.revision === model.description.checkpoint.revision,
    'Direct Kev checkpoint differs from the catalog.'
  );
  failUnless(
    manifest.base.repository === DIRECT_KEV06_BASE.repository && manifest.base.revision === DIRECT_KEV06_BASE.revision,
    'Direct Kev base checkpoint differs from its pin.'
  );
  validateDirectKevManifestFiles(manifest.files);
}

async function validateAvailableDirectKevFiles(directory: string, manifest: DirectKevManifest): Promise<void> {
  const actualNames = await listLocalFiles(directory);
  const localAssets = actualNames.filter((name) => name !== 'manifest.json');
  for (const name of localAssets) {
    const metadata = manifest.files[name];
    failUnless(metadata, 'Direct Kev package contains an undeclared file: ' + name + '.');
    const bytes = await readFile(path.join(directory, ...name.split('/')));
    failUnless(metadata.bytes === bytes.byteLength, 'Direct Kev file size differs from manifest: ' + name + '.');
    failUnless(metadata.sha256 === sha256(bytes), 'Direct Kev file hash differs from manifest: ' + name + '.');
  }
}

export async function createDirectKev06ArtifactLockFromDirectory(
  model: CuratedModel,
  artifactDirectory: string,
  expectedManifestSha256: string = directKevManifestSha256
): Promise<DirectModelArtifactLock> {
  const upstreams = validateDirectKevModel(model);
  const absoluteDirectory = path.resolve(artifactDirectory);
  const relativeDirectory = path.relative(packageRoot, absoluteDirectory);
  failUnless(
    relativeDirectory !== '' && !relativeDirectory.startsWith('..') && !path.isAbsolute(relativeDirectory),
    'Direct Kev artifacts must be inside the web-decision package.'
  );
  const directoryInfo = await lstat(absoluteDirectory);
  failUnless(
    directoryInfo.isDirectory() && !directoryInfo.isSymbolicLink(),
    'Direct Kev artifact directory is invalid.'
  );

  const sourceManifestPath = path.join(absoluteDirectory, 'manifest.json');
  const manifestInfo = await lstat(sourceManifestPath);
  failUnless(manifestInfo.isFile() && !manifestInfo.isSymbolicLink(), 'Direct Kev manifest must be a regular file.');
  const manifestFile = await readJson(sourceManifestPath);
  failUnless(isRecord(manifestFile.value), 'Direct Kev manifest must be an object.');
  const canonicalBytes = canonicalManifestBytes(manifestFile.value);
  const manifest = (await readDirectKev06ManifestResponse(
    new Response(manifestFile.bytes.toString('utf8')),
    expectedManifestSha256
  )) as DirectKevManifest;
  validateDirectKevManifestMetadata(model, manifest);
  await validateAvailableDirectKevFiles(absoluteDirectory, manifest);
  const sourcePath = path.posix.join(relativeDirectory.split(path.sep).join('/'), 'manifest.json');
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath,
      rawSha256: sha256(manifestFile.bytes),
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: manifest.experimental,
      files: manifest.files
    },
    bundledRuntimeFiles: [],
    upstreams
  };
}

async function readJson(filePath: string): Promise<JsonFile> {
  const bytes = await readFile(filePath);
  return {bytes, value: JSON.parse(bytes.toString('utf8'))};
}

export function validateSpec(spec: unknown): CuratedModel[] {
  failUnless(isRecord(spec), 'Catalog spec must be an object.');
  failUnless(spec.schemaVersion === 1, 'Unsupported catalog spec version.');
  failUnless(Array.isArray(spec.models) && spec.models.length > 0, 'Catalog must contain at least one curated model.');
  const modelIds = new Set<string>();
  for (const candidate of spec.models) {
    failUnless(isRecord(candidate), 'Catalog model entries must be objects.');
    const model = candidate;
    failUnless(
      typeof model.modelId === 'string' && /^[a-z0-9][a-z0-9.-]*$/u.test(model.modelId),
      'Model spec needs a valid modelId.'
    );
    failUnless(isRecord(model.description), 'Catalog model descriptions must be objects.');
    const description = model.description;
    failUnless(isRecord(description.backend), 'Catalog backends must be objects.');
    failUnless(isRecord(description.assets), 'Catalog assets must be objects.');
    validateModelPrivateInputs(model);
    failUnless(!modelIds.has(model.modelId), 'Catalog modelIds must be unique.');
    modelIds.add(model.modelId);
    failUnless(description.backend.name === 'tvm-webgpu', 'Catalog models must use TVM WebGPU.');
    failUnless(description.assets.integrity === 'pinned-manifest', 'Catalog models must pin their manifests.');
    failUnless(!Object.hasOwn(model, 'model'), 'Use modelId as the catalog identifier.');
    failUnless(!Object.hasOwn(description, 'model'), 'Model descriptions must not duplicate modelId.');
    for (const key of ['assetsUrl', 'assetUrl', 'baseUrl']) {
      failUnless(!Object.hasOwn(description, key), 'Catalog descriptions must not accept custom asset URLs.');
      failUnless(!Object.hasOwn(description.assets, key), 'Catalog assets must not accept custom asset URLs.');
    }
    for (const key of ['manifestSha256', 'wasmSha256', 'sourceDataSha256', 'requiredFiles']) {
      failUnless(!Object.hasOwn(description.assets, key), 'Artifact hashes must be generated, not curated.');
    }
    if (Object.hasOwn(description.assets, 'directArtifactRoot')) {
      const checkpoint = description.checkpoint;
      failUnless(
        model.modelId === 'kev-0.6b-q4f16' && description.adapter === 'kev06',
        'Direct artifact roots are Kev-only.'
      );
      failUnless(
        isRecord(checkpoint) &&
          checkpoint.repository === DIRECT_KEV06_CHECKPOINT.repository &&
          checkpoint.revision === DIRECT_KEV06_CHECKPOINT.revision,
        'Direct artifact roots require the direct Kev checkpoint.'
      );
      failUnless(
        isHttpsDirectory(description.assets.directArtifactRoot),
        'Direct artifact root must be an HTTPS directory.'
      );
    }
  }
  return spec.models as CuratedModel[];
}

function buildBundledFileRecords(
  manifest: Pick<KevManifest, 'files'>,
  inputs: readonly Readonly<{manifestName: string; sourcePath: string; bytes: Buffer}>[]
): ModelArtifactLock['bundledRuntimeFiles'] {
  return inputs.map(({manifestName, sourcePath, bytes}) => {
    const declared = manifest.files?.[manifestName];
    const digest = sha256(bytes);
    failUnless(declared, 'Manifest is missing bundled file ' + manifestName + '.');
    failUnless(declared.sha256 === digest, 'Bundled file hash differs from manifest: ' + manifestName + '.');
    failUnless(declared.bytes === bytes.byteLength, 'Bundled file size differs from manifest: ' + manifestName + '.');
    return {manifestName, sourcePath, bytes: bytes.byteLength, sha256: digest};
  });
}

function validateManifest(
  model: CuratedModel,
  manifest: KevManifest,
  manifestBytes: Buffer
): ModelArtifactLock['manifest'] {
  const digest = sha256(canonicalManifestBytes(manifest));
  failUnless(digest === KEV06_MANIFEST_SHA256, 'Canonical Kev manifest digest differs from the runtime pin.');
  failUnless(manifest.model === model.modelId, 'Kev manifest model does not match the curated modelId.');
  failUnless(
    manifest.backend === model.description.backend.name,
    'Kev manifest backend does not match the curated backend.'
  );
  failUnless(
    manifest.checkpoint?.repository === model.description.checkpoint.repository,
    'Kev repository differs from the manifest.'
  );
  failUnless(
    manifest.checkpoint?.revision === model.description.checkpoint.revision,
    'Kev revision differs from the manifest.'
  );
  failUnless(
    manifest.checkpoint?.repository === EXPERIMENTAL_KEV_UPSTREAM_REPOSITORY,
    'Kev manifest repository differs from the upstream pin.'
  );
  failUnless(
    manifest.checkpoint?.revision === EXPERIMENTAL_KEV_UPSTREAM_REVISION,
    'Kev manifest revision differs from the upstream pin.'
  );
  failUnless(
    manifest.checkpoint?.weightSha256 === EXPERIMENTAL_KEV_UPSTREAM_SOURCE_SHA256,
    'Kev source data hash differs from the upstream pin.'
  );
  failUnless(typeof manifest.experimental === 'boolean', 'Kev manifest must preserve its experimental flag.');
  return {
    sourcePath: manifestPath,
    rawSha256: sha256(manifestBytes),
    canonicalSha256: digest,
    canonicalBytes: canonicalManifestBytes(manifest).byteLength,
    experimental: manifest.experimental,
    files: manifest.files
  };
}

async function createKev06ArtifactLock(
  model: CuratedModel,
  localDirectArtifactDirectory: string = directKevArtifactDirectory
): Promise<CatalogArtifactLock> {
  if (isDirectKevCheckpoint(model)) {
    return createDirectKev06ArtifactLockFromDirectory(model, localDirectArtifactDirectory);
  }
  const [manifestFile, runtimeBytes, mapBytes] = await Promise.all([
    readJson(path.join(packageRoot, manifestPath)),
    Promise.all(bundledFiles.map(([, sourcePath]) => readFile(path.join(packageRoot, sourcePath)))),
    readFile(path.join(packageRoot, mapPath))
  ]);
  const {bytes: manifestBytes, value: rawManifest} = manifestFile;
  failUnless(isRecord(rawManifest), 'Kev manifest must be an object.');
  const manifest = rawManifest as unknown as KevManifest;
  const manifestRecord = validateManifest(model, manifest, manifestBytes);
  const bundledRuntimeFiles = buildBundledFileRecords(
    manifest,
    bundledFiles.map(([manifestName, sourcePath], index) => ({
      manifestName,
      sourcePath,
      bytes: runtimeBytes[index] as Buffer
    }))
  );
  failUnless(
    sha256(mapBytes) === EXPERIMENTAL_KEV_UPSTREAM_MAP_SHA256,
    'Upstream shard-map hash differs from its pin.'
  );
  return {
    schemaVersion: 1,
    manifest: manifestRecord,
    bundledRuntimeFiles,
    upstream: {
      repository: EXPERIMENTAL_KEV_UPSTREAM_REPOSITORY,
      revision: EXPERIMENTAL_KEV_UPSTREAM_REVISION,
      sourcePath: EXPERIMENTAL_KEV_UPSTREAM_SOURCE_PATH,
      sourceBytes: EXPERIMENTAL_KEV_UPSTREAM_SOURCE_BYTES,
      sourceSha256: EXPERIMENTAL_KEV_UPSTREAM_SOURCE_SHA256,
      shardMapPath: mapPath,
      shardMapSha256: sha256(mapBytes)
    }
  };
}

async function createKananaArtifactLock(model: CuratedModel): Promise<ModelArtifactLock> {
  const manifestFile = await readJson(path.join(packageRoot, kananaManifestPath));
  failUnless(isRecord(manifestFile.value), 'Kanana package manifest must be an object.');
  const manifest = manifestFile.value;
  failUnless(manifest.format === 'web-decision-kanana-tvm-artifacts-v1', 'Kanana package manifest format is invalid.');
  failUnless(model.modelId === KANANA_MODEL_ID, 'Kanana catalog model ID differs from the pinned model.');
  failUnless(manifest.modelId === KANANA_MODEL_ID, 'Kanana artifact model ID differs from the catalog.');
  failUnless(manifest.repository === KANANA_REPOSITORY, 'Kanana repository differs from the pinned model.');
  failUnless(manifest.revision === KANANA_REVISION, 'Kanana revision differs from the pinned model.');
  failUnless(
    manifest.checkpointSha256 === KANANA_SAFETENSORS_SPEC.fileSha256,
    'Kanana checkpoint hash differs from the pin.'
  );
  failUnless(isRecord(manifest.files), 'Kanana package manifest has no file inventory.');
  const runtime = isRecord(manifest.runtime) ? manifest.runtime : {};
  const textGraph = isRecord(runtime.textGraph) ? runtime.textGraph : {};
  const visionGraph = isRecord(runtime.visionGraph) ? runtime.visionGraph : {};
  failUnless(textGraph.mode === 'checkpoint_full', 'Kanana text graph must use the full checkpoint.');
  failUnless(textGraph.graphWeights === 354, 'Kanana text graph must contain 354 graph weights.');
  failUnless(visionGraph.graphWeights === 333, 'Kanana vision graph must contain 333 graph weights.');

  const files: Record<string, ManifestFile> = {};
  const bundledRuntimeFiles = [];
  for (const name of Object.keys(manifest.files)) {
    const declared = manifest.files[name];
    failUnless(isRecord(declared), 'Kanana package file metadata is invalid: ' + name + '.');
    const sourcePath = `assets/kanana/${name}`;
    const bytes = await readFile(path.join(packageRoot, sourcePath));
    const digest = sha256(bytes);
    failUnless(
      declared.bytes === bytes.byteLength,
      'Kanana package file size differs from its manifest: ' + name + '.'
    );
    failUnless(declared.sha256 === digest, 'Kanana package file hash differs from its manifest: ' + name + '.');
    files[name] = {bytes: bytes.byteLength, sha256: digest};
    bundledRuntimeFiles.push({manifestName: name, sourcePath, bytes: bytes.byteLength, sha256: digest});
  }
  const rangeManifestPath = 'assets/kanana/safetensors-range-manifest.json';
  const rangeManifest = await readJson(path.join(packageRoot, rangeManifestPath));
  failUnless(isRecord(rangeManifest.value), 'Kanana range manifest must be an object.');
  failUnless(
    rangeManifest.value.model === KANANA_MODEL_ID &&
      rangeManifest.value.repository === KANANA_REPOSITORY &&
      rangeManifest.value.revision === KANANA_REVISION &&
      rangeManifest.value.path === KANANA_SAFETENSORS_SPEC.path &&
      rangeManifest.value.totalBytes === KANANA_SAFETENSORS_SPEC.totalBytes &&
      rangeManifest.value.headerSha256 === KANANA_SAFETENSORS_SPEC.headerSha256 &&
      rangeManifest.value.tensorCount === KANANA_SAFETENSORS_SPEC.tensorCount,
    'Kanana range manifest differs from the pinned checkpoint.'
  );
  const canonicalBytes = canonicalManifestBytes(manifest);
  const rangeManifestRecord = files['safetensors-range-manifest.json'];
  failUnless(rangeManifestRecord, 'Kanana range manifest is missing from the package file inventory.');

  return {
    schemaVersion: 1,
    manifest: {
      sourcePath: kananaManifestPath,
      rawSha256: sha256(manifestFile.bytes),
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: false,
      files
    },
    bundledRuntimeFiles,
    upstream: {
      repository: KANANA_REPOSITORY,
      revision: KANANA_REVISION,
      sourcePath: KANANA_SAFETENSORS_SPEC.path,
      sourceBytes: KANANA_SAFETENSORS_SPEC.totalBytes,
      sourceSha256: KANANA_SAFETENSORS_SPEC.fileSha256,
      rangeManifestPath,
      rangeManifestSha256: rangeManifestRecord.sha256
    }
  };
}

async function createQwen35ArtifactLock(model: CuratedModel): Promise<CatalogArtifactLock> {
  failUnless(model.modelId === qwen35ModelId, 'Qwen3.5 catalog model ID differs from its pinned model.');
  failUnless(model.description.adapter === 'strands-qwen35', 'Qwen3.5 package requires its dedicated adapter.');
  failUnless(
    model.description.checkpoint.repository === qwen35Repository &&
      model.description.checkpoint.revision === qwen35Revision,
    'Qwen3.5 catalog checkpoint differs from its immutable pin.'
  );

  const manifestFile = await readJson(path.join(packageRoot, qwen35ManifestPath));
  const manifest = manifestFile.value;
  failUnless(isRecord(manifest), 'Qwen3.5 package manifest must be an object.');
  failUnless(
    manifest.format === 'web-decision-qwen35-tvm-artifacts-v1' &&
      manifest.modelId === qwen35ModelId &&
      manifest.repository === qwen35Repository &&
      manifest.revision === qwen35Revision &&
      manifest.experimental === false,
    'Qwen3.5 package manifest differs from its artifact pin.'
  );
  failUnless(isRecord(manifest.files), 'Qwen3.5 package manifest has no file inventory.');
  const names = Object.keys(manifest.files);
  failUnless(
    JSON.stringify([...names].sort()) === JSON.stringify([...qwen35Files].sort()),
    'Qwen3.5 package manifest file set differs from its graph and source inventory.'
  );

  const files: Record<string, ManifestFile> = {};
  const bundledRuntimeFiles: NonNullable<ModelArtifactLock['bundledRuntimeFiles']>[number][] = [];
  for (const name of names) {
    failUnless(safeManifestPath(name), 'Qwen3.5 package manifest contains an unsafe file path.');
    const expected = manifest.files[name];
    failUnless(
      isRecord(expected) &&
        Object.keys(expected).sort().join(',') === 'bytes,sha256' &&
        Number.isSafeInteger(expected.bytes) &&
        (expected.bytes as number) > 0 &&
        typeof expected.sha256 === 'string' &&
        /^[0-9a-f]{64}$/u.test(expected.sha256),
      'Qwen3.5 package manifest has invalid file metadata: ' + name + '.'
    );
    const sourcePath = `assets/qwen35/${name}`;
    const bytes = await readFile(path.join(packageRoot, sourcePath));
    const digest = sha256(bytes);
    failUnless(expected.bytes === bytes.byteLength, 'Qwen3.5 package asset size differs: ' + name + '.');
    failUnless(expected.sha256 === digest, 'Qwen3.5 package asset hash differs: ' + name + '.');
    files[name] = {bytes: bytes.byteLength, sha256: digest};
    bundledRuntimeFiles.push({manifestName: name, sourcePath, bytes: bytes.byteLength, sha256: digest});
  }

  const wordManifest = await readJson(path.join(packageRoot, 'assets/qwen35/pinned-word-assets-manifest.json'));
  const sourceInventoryFile = await readJson(path.join(packageRoot, 'assets/qwen35/source-range-inventory.json'));
  failUnless(
    isRecord(wordManifest.value) && wordManifest.value.format === 'web-decision-qwen35-pinned-word-assets-v2',
    'Qwen3.5 word manifest format is invalid.'
  );
  const inventory = sourceInventoryFile.value;
  failUnless(
    isRecord(inventory) &&
      inventory.format === 'web-decision-qwen35-source-range-inventory-v1' &&
      inventory.wordManifestSha256 === sha256(wordManifest.bytes) &&
      inventory.maxRangeBytes === 8 * 1024 * 1024,
    'Qwen3.5 source range inventory differs from its packaged word manifest.'
  );
  const rangeAssets = inventory.assets;
  failUnless(isRecord(rangeAssets), 'Qwen3.5 source range inventory has no assets.');
  const wordAssets = isRecord(wordManifest.value.assets) ? wordManifest.value.assets : undefined;
  failUnless(wordAssets, 'Qwen3.5 word manifest has no upstream inventory.');
  const roles = ['base', 'lora', 'head'] as const;
  failUnless(
    JSON.stringify(Object.keys(wordAssets).sort()) === JSON.stringify([...roles].sort()) &&
      JSON.stringify(Object.keys(rangeAssets).sort()) === JSON.stringify([...roles].sort()),
    'Qwen3.5 upstream asset set differs from the pinned base, LoRA, and pointer head.'
  );
  const upstreams = roles.map((role) => {
    const wordAsset = wordAssets[role];
    const rangeAsset = rangeAssets[role];
    failUnless(isRecord(wordAsset) && isRecord(wordAsset.source), 'Qwen3.5 source metadata is invalid: ' + role + '.');
    failUnless(isRecord(rangeAsset) && isRecord(rangeAsset.source), 'Qwen3.5 range metadata is invalid: ' + role + '.');
    const source = wordAsset.source;
    const rangeSource = rangeAsset.source;
    failUnless(
      source.repository === rangeSource.repository &&
        source.revision === rangeSource.revision &&
        source.file === rangeSource.file &&
        source.bytes === rangeSource.bytes &&
        source.sha256 === rangeSource.sha256,
      'Qwen3.5 range source differs from its word manifest: ' + role + '.'
    );
    failUnless(
      typeof source.repository === 'string' &&
        typeof source.revision === 'string' &&
        /^[a-f0-9]{40}$/u.test(source.revision) &&
        typeof source.file === 'string' &&
        Number.isSafeInteger(source.bytes) &&
        typeof source.sha256 === 'string' &&
        /^[0-9a-f]{64}$/u.test(source.sha256),
      'Qwen3.5 upstream pin is incomplete: ' + role + '.'
    );
    const sourceBytes = source.bytes as number;
    return {
      role,
      repository: source.repository,
      revision: source.revision,
      sourcePath: source.file,
      sourceBytes,
      sourceSha256: source.sha256
    };
  });
  const adapterUpstream = upstreams.find(({role}) => role === 'lora');
  failUnless(
    adapterUpstream?.repository === qwen35Repository && adapterUpstream.revision === qwen35Revision,
    'Qwen3.5 adapter weights differ from the catalog checkpoint.'
  );

  const canonicalBytes = canonicalManifestBytes(manifest);
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath: qwen35ManifestPath,
      rawSha256: sha256(manifestFile.bytes),
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: manifest.experimental,
      files
    },
    bundledRuntimeFiles,
    upstreams
  };
}

async function createMapika2bArtifactLock(model: CuratedModel): Promise<CatalogArtifactLock> {
  failUnless(
    model.modelId === mapika2bModelId &&
      model.description.adapter === 'mapika2b' &&
      model.description.checkpoint.repository === mapika2bRepository &&
      model.description.checkpoint.revision === mapika2bRevision,
    'Mapika catalog checkpoint differs from its immutable pin.'
  );
  const manifestFile = await readJson(path.join(packageRoot, mapika2bManifestPath));
  const manifest = manifestFile.value;
  failUnless(
    sha256(manifestFile.bytes) === mapika2bManifestSha256 &&
      isRecord(manifest) &&
      manifest.format === 'web-decision-mapika2b-tvm-artifacts-v1' &&
      manifest.modelId === mapika2bModelId &&
      manifest.repository === mapika2bRepository &&
      manifest.revision === mapika2bRevision &&
      manifest.experimental === false &&
      isRecord(manifest.files),
    'Mapika package manifest differs from its immutable pin.'
  );
  failUnless(
    JSON.stringify(Object.keys(manifest.files).sort()) === JSON.stringify([...mapika2bFiles].sort()),
    'Mapika manifest file set differs from the pinned graph and source inventory.'
  );
  const files: Record<string, ManifestFile> = {};
  const bundledRuntimeFiles: ModelArtifactLock['bundledRuntimeFiles'][number][] = [];
  for (const name of mapika2bFiles) {
    const expected = manifest.files[name];
    failUnless(
      isRecord(expected) && typeof expected.sha256 === 'string' && Number.isSafeInteger(expected.bytes),
      'Mapika asset metadata is invalid: ' + name + '.'
    );
    const sourcePath = name.startsWith('vision/') ? `assets/qwen35/${name}` : `assets/mapika2b/${name}`;
    const bytes = await readFile(path.join(packageRoot, sourcePath));
    const digest = sha256(bytes);
    failUnless(
      expected.bytes === bytes.byteLength && expected.sha256 === digest,
      'Mapika package asset differs from its pin: ' + name + '.'
    );
    files[name] = {bytes: bytes.byteLength, sha256: digest};
    bundledRuntimeFiles.push({manifestName: name, sourcePath, bytes: bytes.byteLength, sha256: digest});
  }
  const upstreams = [
    {
      role: 'text',
      sourcePath: 'model.safetensors',
      sourceBytes: 3_763_692_048,
      sourceSha256: '1265b014ce710ef219eb137792705bc0e15a59f1c68460cf26394ae5416876e1'
    },
    {
      role: 'vision',
      sourcePath: 'vision/visual.safetensors',
      sourceBytes: 662_866_152,
      sourceSha256: 'bf7a6edb1196c9478f63736079aef71d4b0faa98c3c37fcc09f0239cc53d1c97'
    }
  ].map((source) => ({...source, repository: mapika2bRepository, revision: mapika2bRevision}));
  const canonicalBytes = canonicalManifestBytes(manifest);
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath: mapika2bManifestPath,
      rawSha256: mapika2bManifestSha256,
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: false,
      files
    },
    bundledRuntimeFiles,
    upstreams
  };
}

const gemma4V2CatalogPins = {
  'strands-gemma4-v2': {
    modelId: 'strands-decider-e2b-gemma4-v2-2611',
    repository: 'StrandsAgents/strands-decider-E2B-gemma4-v2-2611',
    revision: 'a5f32ea1bffe2e91c25c0c641d444e8115e28212',
    weightSha256: '593a28a67754653c7ffffff80a5186f18966cc6262c2f4f097414c187e5fd48c',
    weightBytes: 10246621918,
    readoutSha256: '37b3f1c4670f1afb78007624e3ec2a2f55503d9b78602216e2f29a4cfb5111f6',
    readoutBytes: 783472,
    manifestHash: '1928234c2bb44e6e4c0a7eea9353f4a3735a252f9ea0f3bc1b28c921f17892ed',
    names: [
      'graph.wasm',
      'local.bin',
      'global.bin',
      'scoring.bin',
      'source-inventory.json',
      'decoder-bindings.json',
      'vision-bindings.json'
    ]
  },
  'strands-gemma4-v2-e4b': {
    modelId: 'strands-decider-e4b-gemma4-v2-2611',
    repository: 'StrandsAgents/strands-decider-E4B-gemma4-v2-2611',
    revision: '1717bca732ba4ef8c8c531fbc9875fafaf858811',
    weightSha256: '125f1bb17ddcc6806b706675840d706b1fbdef9f75a001ee536ab1657e9d5cfd',
    weightBytes: 15992595884,
    readoutSha256: '9e811750f3561cd607ba1fad78ab2ad2f29f8b43a527f07f4e8554f367af6e5c',
    readoutBytes: 1305712,
    manifestHash: '820d4c6880dc92da1eebdb0ac9f66edb5881d1ed968ae27f4eb90f3540bc8fe1',
    names: [
      'gemma4-v2-e4b.json',
      'decoder-bindings.json',
      'graph.wasm',
      'rope-global.f32',
      'rope-local.f32',
      'scoring-e4b.bin',
      'source-inventory.json',
      'vision-bindings.json'
    ]
  }
} as const;
type Gemma4V2CatalogAdapter = keyof typeof gemma4V2CatalogPins;

async function createGemma4V2ArtifactLock(
  model: CuratedModel,
  adapter: Gemma4V2CatalogAdapter
): Promise<CatalogArtifactLock> {
  const {modelId, repository, revision, weightSha256, weightBytes, readoutSha256, readoutBytes, manifestHash, names} =
    gemma4V2CatalogPins[adapter];
  const directory = 'assets/' + adapter;
  const manifestPath = directory + '/manifest.json';
  failUnless(
    model.modelId === modelId &&
      model.description.checkpoint.repository === repository &&
      model.description.checkpoint.revision === revision &&
      model.description.checkpoint.weightSha256 === weightSha256,
    'Gemma v2 catalog checkpoint differs from its immutable pin.'
  );
  const manifestFile = await readJson(path.join(packageRoot, manifestPath));
  const manifest = manifestFile.value;
  failUnless(
    sha256(manifestFile.bytes) === manifestHash &&
      isRecord(manifest) &&
      manifest.format === 'web-decision-strands-gemma4-v2-tvm-artifacts-v1' &&
      manifest.modelId === modelId &&
      manifest.repository === repository &&
      manifest.revision === revision &&
      manifest.backend === 'tvm-webgpu' &&
      manifest.experimental === false &&
      isRecord(manifest.files),
    'Gemma v2 manifest differs from its immutable pin.'
  );
  failUnless(
    JSON.stringify(Object.keys(manifest.files).sort()) === JSON.stringify([...names].sort()),
    'Gemma v2 manifest file set differs from its pinned inventory.'
  );
  const files: Record<string, ManifestFile> = {};
  const bundledRuntimeFiles: ModelArtifactLock['bundledRuntimeFiles'][number][] = [];
  for (const name of names) {
    const expected = manifest.files[name];
    failUnless(
      isRecord(expected) && typeof expected.sha256 === 'string' && Number.isSafeInteger(expected.bytes),
      'Invalid Gemma v2 asset metadata: ' + name + '.'
    );
    const sourcePath = directory + '/' + name;
    const bytes = await readFile(path.join(packageRoot, sourcePath));
    const digest = sha256(bytes);
    failUnless(
      expected.bytes === bytes.byteLength && expected.sha256 === digest,
      'Gemma v2 asset differs from its pin: ' + name + '.'
    );
    files[name] = {bytes: bytes.byteLength, sha256: digest};
    bundledRuntimeFiles.push({manifestName: name, sourcePath, bytes: bytes.byteLength, sha256: digest});
  }
  const canonicalBytes = canonicalManifestBytes(manifest);
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath: manifestPath,
      rawSha256: manifestHash,
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: false,
      files
    },
    bundledRuntimeFiles,
    upstreams: [
      {
        role: 'checkpoint',
        repository,
        revision,
        sourcePath: 'model.safetensors',
        sourceBytes: weightBytes,
        sourceSha256: weightSha256
      },
      {
        role: 'readout',
        repository,
        revision,
        sourcePath: 'readout.safetensors',
        sourceBytes: readoutBytes,
        sourceSha256: readoutSha256
      }
    ]
  };
}

async function createGemma4V1ArtifactLock(model: CuratedModel): Promise<CatalogArtifactLock> {
  const directory = 'assets/strands-gemma4-v1';
  const sourcePath = directory + '/manifest.json';
  const {bytes, value} = await readJson(path.join(packageRoot, sourcePath));
  const rawSha256 = sha256(bytes);
  failUnless(
    model.modelId === 'strands-decider-e2b-gemma4-v1-2610' &&
      rawSha256 === 'dd0c1f78442cd4ec4d3fc2766def0a53b7dcf350772df2d249ac06cbdd490faa',
    'Gemma v1 manifest differs from its immutable pin.'
  );
  type Source = Readonly<{repository: string; revision: string; file: string; bytes: number; sha256: string}>;
  const manifest = value as {
    modelId: string;
    base: Source;
    adapter: Source;
    pointer: Source;
    files: KevManifest['files'];
  };
  failUnless(
    manifest.modelId === model.modelId &&
      model.description.checkpoint.repository === manifest.adapter.repository &&
      model.description.checkpoint.revision === manifest.adapter.revision &&
      model.description.checkpoint.weightSha256 === manifest.adapter.sha256,
    'Gemma v1 catalog checkpoint differs from its immutable pin.'
  );
  const bundledRuntimeFiles = buildBundledFileRecords(
    manifest,
    await Promise.all(
      Object.keys(manifest.files).map(async (manifestName) => {
        const sourcePath = directory + '/' + manifestName;
        return {manifestName, sourcePath, bytes: await readFile(path.join(packageRoot, sourcePath))};
      })
    )
  );
  const canonicalBytes = canonicalManifestBytes(manifest);
  const upstreams = Object.entries({
    checkpoint: manifest.base,
    adapter: manifest.adapter,
    readout: manifest.pointer
  }).map(([role, item]) => ({
    role,
    repository: item.repository,
    revision: item.revision,
    sourcePath: item.file,
    sourceBytes: item.bytes,
    sourceSha256: item.sha256
  }));
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath,
      rawSha256,
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: false,
      files: manifest.files
    },
    bundledRuntimeFiles,
    upstreams
  };
}

async function createGemma4V1E4BArtifactLock(model: CuratedModel): Promise<CatalogArtifactLock> {
  const modelId = 'strands-decider-e4b-gemma4-v1-2610';
  const repository = 'StrandsAgents/strands-decider-E4B-gemma4-v1-2610';
  const revision = '1344d44397c457f3be34b8ff15c593b41248c6bf';
  const manifestPath = 'assets/strands-gemma4-v1-e4b/manifest.json';
  const expected = {
    'graph.wasm': E4B_V1_STATIC.graph,
    'decoder-bindings.json': E4B_V1_STATIC.bindings,
    'base.inventory.json': E4B_V1_STATIC.baseInventory,
    'adapter.inventory.json': E4B_V1_STATIC.adapterInventory,
    'head.inventory.json': E4B_V1_STATIC.headInventory
  };
  failUnless(
    model.modelId === modelId &&
      model.description.adapter === 'strands-gemma4-v1-e4b' &&
      model.description.checkpoint.repository === repository &&
      model.description.checkpoint.revision === revision &&
      model.description.checkpoint.weightSha256 === '0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944',
    'Gemma E4B v1 catalog checkpoint differs from its immutable pin.'
  );
  const manifestFile = await readJson(path.join(packageRoot, manifestPath));
  const manifest = manifestFile.value;
  failUnless(
    sha256(manifestFile.bytes) === '2773579fd6ea5f1cd5e082c1b087f9fa9926c43282ba6ed67d2316593102ef9d' &&
      isRecord(manifest) &&
      manifest.format === 'web-decision-strands-gemma4-v1-e4b-tvm-artifacts-v1' &&
      manifest.modelId === modelId &&
      manifest.backend === 'tvm-webgpu' &&
      manifest.experimental === false &&
      isRecord(manifest.files) &&
      JSON.stringify(manifest.files) === JSON.stringify(expected),
    'Gemma E4B v1 manifest differs from its immutable pin.'
  );
  const bundledRuntimeFiles = await Promise.all(
    Object.entries(expected).map(async ([name, metadata]) => {
      const sourcePath = `assets/strands-gemma4-v1-e4b/${name}`;
      const bytes = await readFile(path.join(packageRoot, sourcePath));
      failUnless(
        bytes.byteLength === metadata.bytes && sha256(bytes) === metadata.sha256,
        'Gemma E4B v1 asset differs: ' + name
      );
      return {manifestName: name, sourcePath, ...metadata};
    })
  );
  const canonicalBytes = canonicalManifestBytes(manifest);
  return {
    schemaVersion: 1,
    manifest: {
      sourcePath: manifestPath,
      rawSha256: sha256(manifestFile.bytes),
      canonicalSha256: sha256(canonicalBytes),
      canonicalBytes: canonicalBytes.byteLength,
      experimental: false,
      files: expected
    },
    bundledRuntimeFiles,
    upstreams: [
      {
        role: 'base',
        repository: 'google/gemma-4-E4B-it',
        revision: 'ee0ef6023621cff504d758262d4e04895a5af4a2',
        sourcePath: 'model.safetensors',
        sourceBytes: 15992595884,
        sourceSha256: 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503'
      },
      {
        role: 'lora',
        repository,
        revision,
        sourcePath: 'lora/adapter_model.safetensors',
        sourceBytes: 418644768,
        sourceSha256: '0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944'
      },
      {
        role: 'head',
        repository,
        revision,
        sourcePath: 'head.safetensors',
        sourceBytes: 15755752,
        sourceSha256: '609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113'
      }
    ]
  };
}

export async function createModelArtifactLock(
  model: CuratedModel,
  options: Readonly<{directKevArtifactDirectory?: string}> = {}
): Promise<CatalogArtifactLock> {
  if (model.description.adapter === 'kev06')
    return createKev06ArtifactLock(model, options.directKevArtifactDirectory ?? directKevArtifactDirectory);
  if (model.description.adapter === 'kanana') return createKananaArtifactLock(model);
  if (model.description.adapter === 'strands-qwen35') return createQwen35ArtifactLock(model);
  if (model.description.adapter === 'mapika2b') return createMapika2bArtifactLock(model);
  const adapter = model.description.adapter;
  if (adapter === 'strands-gemma4-v2' || adapter === 'strands-gemma4-v2-e4b')
    return createGemma4V2ArtifactLock(model, adapter);
  if (model.description.adapter === 'strands-gemma4-v1') return createGemma4V1ArtifactLock(model);
  if (model.description.adapter === 'strands-gemma4-v1-e4b') return createGemma4V1E4BArtifactLock(model);
  throw new Error('No artifact recipe is registered for adapter ' + model.description.adapter + '.');
}

async function createArtifactLock(
  models: readonly CuratedModel[],
  options: CatalogGenerationOptions
): Promise<ArtifactLockFile> {
  const records = await Promise.all(
    models.map(async (model): Promise<readonly [string, CatalogArtifactLock]> => [
      model.modelId,
      await createModelArtifactLock(model, options)
    ])
  );
  return {schemaVersion: 1, byModelId: Object.fromEntries(records)};
}

function readDirectKevArtifactDirectory(args: readonly string[]): string {
  const option = '--kev-direct-artifact-dir';
  const index = args.indexOf(option);
  if (index < 0) return directKevArtifactDirectory;
  failUnless(args.indexOf(option, index + 1) < 0, 'Direct Kev artifact directory option must appear once.');
  const value = args[index + 1];
  failUnless(
    typeof value === 'string' && value.length > 0 && !value.startsWith('--'),
    'Direct Kev artifact directory is missing.'
  );
  failUnless(!value.includes('://'), 'Direct Kev artifact directory must be a local filesystem path.');
  return path.resolve(packageRoot, value);
}

function renderCatalogModule(): string {
  return `import modelSpec from './model-spec.json' with {type: 'json'};
import artifactLock from './artifacts.lock.json' with {type: 'json'};

import type {
  CatalogModelDescription,
  ModelArtifactLock,
  ModelCatalogEntry,
  ModelId,
  ModelIdTuple
} from './types.generated.js';

type CuratedModelSpec = Readonly<{
  modelId: ModelId;
  description: Omit<CatalogModelDescription, 'assets'> & {
    assets: Omit<CatalogModelDescription['assets'], 'manifestSha256' | 'requiredFiles'>;
  };
}>;
const models = modelSpec.models as unknown as readonly CuratedModelSpec[];
const artifactsByModelId = artifactLock.byModelId as unknown as Readonly<Record<ModelId, ModelArtifactLock>>;

function deepFreeze<T>(value: T): Readonly<T> {
  if (!value || typeof value !== 'object' || Object.isFrozen(value)) return value;
  for (const child of Object.values(value)) deepFreeze(child);
  return Object.freeze(value);
}

const catalog: ModelCatalogEntry[] = models.map((model) => {
  const artifacts = artifactsByModelId[model.modelId];
  return {
    modelId: model.modelId,
    description: {
      ...model.description,
      assets: {
        ...model.description.assets,
        requiredFiles: ['manifest.json', ...Object.keys(artifacts.manifest.files)],
        manifestSha256: artifacts.manifest.canonicalSha256
      }
    },
    artifacts
  };
});

export const MODEL_CATALOG = deepFreeze(catalog);
export const MODEL_IDS = Object.freeze(MODEL_CATALOG.map((entry) => entry.modelId)) as ModelIdTuple;
export const MODEL_CATALOG_BY_ID = Object.freeze(
  Object.fromEntries(MODEL_CATALOG.map((entry) => [entry.modelId, entry])) as Record<ModelId, ModelCatalogEntry>
);
`;
}

function renderPublicCatalogModule(models: readonly CuratedModel[], artifactLock: ArtifactLockFile): string {
  const catalog = models.map(({modelId, description}) => {
    const artifacts = artifactLock.byModelId[modelId];
    failUnless(artifacts, 'Artifact lock is missing approved model ' + modelId + '.');
    return {
      modelId,
      description: {
        ...description,
        assets: {
          ...description.assets,
          requiredFiles: ['manifest.json', ...Object.keys(artifacts.manifest.files)],
          manifestSha256: artifacts.manifest.canonicalSha256
        }
      }
    };
  });
  return `import type {CatalogModelDescription} from './types.generated.js';
import type {PublicModelId as ModelId} from '../curated/public-model-id.generated.js';

type PublicCatalogEntry = Readonly<{modelId: ModelId; description: CatalogModelDescription}>;

function deepFreeze<T>(value: T): Readonly<T> {
  if (!value || typeof value !== 'object' || Object.isFrozen(value)) return value;
  for (const child of Object.values(value)) deepFreeze(child);
  return Object.freeze(value);
}

const catalog = ${JSON.stringify(catalog, null, 2)} as unknown as readonly PublicCatalogEntry[];
export const APPROVED_MODEL_IDS = Object.freeze(catalog.map(({modelId}) => modelId));
export const MODEL_CATALOG = deepFreeze(catalog);
export const MODEL_CATALOG_BY_ID = Object.freeze(
  Object.fromEntries(MODEL_CATALOG.map((entry) => [entry.modelId, entry])) as Record<ModelId, PublicCatalogEntry>
);
`;
}

function renderPublicModelIdType(models: readonly CuratedModel[]): string {
  const ids = models.map((model) => "'" + model.modelId + "'");
  return 'export type PublicModelId = ' + (ids.length ? ids.join(' | ') : 'never') + ';\n';
}

function renderPublicAdapterLoaders(models: readonly CuratedModel[]): string {
  const adapters = [...new Set(models.map(({description}) => description.adapter))].sort();
  const entries = adapters
    .map((adapter) => `  ${JSON.stringify(adapter)}: () => import('../curated/adapters/${adapter}.ts')`)
    .join(',\n');
  const loaderMap = entries
    ? `{
${entries}
}`
    : '{}';
  return `import type {ModelDescription} from '../curated/types.js';

type ModelAdapterModule = Readonly<{
  loadModel(options: object, description: ModelDescription): Promise<Readonly<{dispose?: () => Promise<void>}>>;
}>;

export const APPROVED_ADAPTER_LOADERS: Readonly<Record<string, () => Promise<ModelAdapterModule>>> = Object.freeze(${loaderMap});
`;
}

export function publicLoadOptionsForAdapter(adapter: string): readonly string[] {
  const commonOptions = ['modelId', 'cache', 'offline', 'signal', 'onProgress'];
  if (adapter === 'kev06') return [...commonOptions, 'maxPrefetchBytes', 'maxInputTokens', 'maxInputCharacters'];
  if (adapter === 'kanana' || adapter === 'strands-qwen35') return commonOptions;
  if (adapter === 'mapika2b') return [...commonOptions, 'temperature', 'temperatureByType', 'limits'];
  if (adapter === 'strands-gemma4-v2' || adapter === 'strands-gemma4-v2-e4b') return [...commonOptions, 'maxLength'];
  if (adapter === 'strands-gemma4-v1' || adapter === 'strands-gemma4-v1-e4b')
    return [...commonOptions, 'maxLength', 'maxBatch', 'maxBatchTokens', 'usePrefixCache'];
  throw new Error('No public load options are defined for adapter ' + adapter + '.');
}

function renderPublicModelLoadOptions(models: readonly CuratedModel[]): string {
  const optionsByModelId = Object.fromEntries(
    models.map(({modelId, description}) => {
      return [modelId, publicLoadOptionsForAdapter(description.adapter)];
    })
  );
  return `export const APPROVED_MODEL_LOAD_OPTIONS: Readonly<Record<string, readonly string[]>> = Object.freeze(${JSON.stringify(optionsByModelId, null, 2)});
`;
}

function renderTypeFiles(models: readonly CuratedModel[]): {types: string; entry: string} {
  const ids = models.map((model) => "'" + model.modelId + "'");
  const idTypes = ids.join(' | ');
  const adapterTypes = [...new Set(models.map((model) => "'" + model.description.adapter + "'"))].join(' | ');
  const tupleTypes = ids.join(', ');
  const typeSource =
    [
      'export type ModelId = ' + idTypes + ';',
      'export type ModelIdTuple = readonly [' + tupleTypes + '];',
      'export type ModelAdapterId = ' + adapterTypes + ';',
      'export interface CatalogModelLimit {',
      "  readonly resource: 'tokens' | 'options' | 'questions' | 'images';",
      "  readonly scope: 'state' | 'question' | 'request';",
      '  readonly min?: number;',
      '  readonly max?: number;',
      '  /** Default maximum the caller may override. */',
      '  readonly defaultMax?: number;',
      '  readonly description?: string;',
      '}',
      'export interface CatalogModelDescription {',
      '  readonly adapter: ModelAdapterId;',
      '  readonly precision: string;',
      '  readonly checkpoint: Readonly<{repository: string; revision: string; weightSha256?: string}>;',
      '  readonly assets: Readonly<{',
      "    integrity: 'pinned-manifest';",
      '    manifestSha256: string;',
      '    location: string;',
      '    directArtifactRoot?: string;',
      '    requiredFiles: readonly string[];',
      '    additionalFiles: string;',
      '  }>;',
      '  readonly licenses: Readonly<Record<string, string>>;',
      '  readonly backend: Readonly<{',
      "    name: 'tvm-webgpu';",
      '    requiredFeatures: readonly string[];',
      '    requiredLimits: Readonly<Record<string, number>>;',
      '    requiresNonFallbackAdapter: boolean;',
      '  }>;',
      '  readonly features: Readonly<{',
      '    textChoice: Readonly<{',
      "      status: 'implemented';",
      '      abstention: string;',
      '      limits: readonly CatalogModelLimit[];',
      '      handling: string;',
      '      tokenCount: string;',
      '      score: Readonly<Record<string, unknown>>;',
      '    }>;',
      '    typedTextQuestionTypes?: readonly string[];',
      "    imageChoice?: Readonly<{status: 'implemented' | 'not-implemented'; limits?: readonly CatalogModelLimit[]}>;",
      "    rating?: Readonly<{status: 'not-implemented'}>;",
      '  }>;',
      '  readonly verification: Readonly<Record<string, string>>;',
      '}',
      'export interface ModelArtifactLock {',
      '  readonly schemaVersion: 1;',
      '  readonly manifest: Readonly<{',
      '    sourcePath: string;',
      '    rawSha256: string;',
      '    canonicalSha256: string;',
      '    canonicalBytes: number;',
      '    experimental: boolean;',
      '    files: Readonly<Record<string, Readonly<{sha256: string; bytes: number}>>>;',
      '  }>;',
      '  readonly bundledRuntimeFiles: readonly Readonly<{',
      '    manifestName: string;',
      '    sourcePath: string;',
      '    bytes: number;',
      '    sha256: string;',
      '  }>[];',
      '  readonly upstream?: Readonly<{',
      '    repository: string;',
      '    revision: string;',
      '    sourcePath: string;',
      '    sourceBytes: number;',
      '    sourceSha256: string;',
      '    shardMapPath?: string;',
      '    shardMapSha256?: string;',
      '    rangeManifestPath?: string;',
      '    rangeManifestSha256?: string;',
      '  }>;',
      '  readonly upstreams?: readonly Readonly<{',
      '    role: string;',
      '    repository: string;',
      '    revision: string;',
      '    sourcePath: string;',
      '    sourceBytes: number;',
      '    sourceSha256: string;',
      '  }>[];',
      '}',
      'export interface ModelCatalogEntry {',
      '  readonly modelId: ModelId;',
      '  readonly description: CatalogModelDescription;',
      '  readonly artifacts: ModelArtifactLock;',
      '}',
      'export declare const MODEL_IDS: ModelIdTuple;',
      'export declare const MODEL_CATALOG: readonly ModelCatalogEntry[];',
      'export declare const MODEL_CATALOG_BY_ID: Readonly<Record<ModelId, ModelCatalogEntry>>;'
    ].join('\n') + '\n';
  return {
    types: typeSource,
    entry: "export * from './types.generated.js';\n"
  };
}

function renderJson(value: unknown): string {
  return JSON.stringify(value, null, 2) + '\n';
}

async function writeOutputs(outputs: readonly (readonly [string, string])[], checkOnly: boolean): Promise<void> {
  for (const [filePath, source] of outputs) {
    const expected = await formatGeneratedTypeScript(filePath, source);
    if (!checkOnly) {
      await writeFile(filePath, expected);
      continue;
    }
    let actual;
    try {
      actual = await readFile(filePath, 'utf8');
    } catch {
      actual = '';
    }
    failUnless(actual === expected, 'Generated file is stale: ' + path.relative(repositoryRoot, filePath));
  }
}

async function formatGeneratedTypeScript(filePath: string, source: string): Promise<string> {
  if (!/\.(?:d\.)?(?:c|m)?ts$/.test(filePath)) return source;
  const temporaryDirectory = await mkdtemp(path.join(tmpdir(), 'web-decision-catalog-'));
  const temporaryFile = path.join(temporaryDirectory, path.basename(filePath));
  const formatter = path.join(
    repositoryRoot,
    'node_modules',
    '.bin',
    process.platform === 'win32' ? 'oxfmt.cmd' : 'oxfmt'
  );
  try {
    await writeFile(temporaryFile, source);
    await execFileAsync(formatter, ['--write', '-c', path.join(repositoryRoot, '.oxfmtrc.json'), temporaryFile], {
      cwd: repositoryRoot,
      shell: process.platform === 'win32'
    });
    return await readFile(temporaryFile, 'utf8');
  } finally {
    await rm(temporaryDirectory, {force: true, recursive: true});
  }
}

async function main(): Promise<void> {
  const {value: rawSpec} = await readJson(specPath);
  const models = validateSpec(rawSpec);
  const artifactLock = await createArtifactLock(models, {
    directKevArtifactDirectory: readDirectKevArtifactDirectory(process.argv.slice(2))
  });
  const [provenanceFile, canonicalPackageRoot, canonicalWorkspaceRoot] = await Promise.all([
    readJson(path.join(catalogRoot, 'model-provenance.json')),
    realpath(packageRoot),
    realpath(repositoryRoot)
  ]);
  const provenance = await validateModelProvenance({
    packageRoot: canonicalPackageRoot,
    workspaceRoot: canonicalWorkspaceRoot,
    modelSpec: rawSpec,
    artifactLock,
    artifactLockBytes: Buffer.from(renderJson(artifactLock)),
    manifestBytes: provenanceFile.bytes,
    expectedManifestSha256: MODEL_PROVENANCE_MANIFEST_SHA256,
    expectedEvidenceRoot: MODEL_PROVENANCE_EVIDENCE_ROOT,
    allowTestFixture: false,
    requireCommitted: false,
    allowPending: true
  });
  const pendingModelIds = new Set(provenance.pendingModelIds);
  const approvedModelIds = new Set(provenance.modelIds.filter((modelId) => !pendingModelIds.has(modelId)));
  const approvedModels = models.filter(({modelId}) => approvedModelIds.has(modelId));
  failUnless(approvedModels.length === approvedModelIds.size, 'Approved provenance references an unknown model.');
  for (const model of approvedModels)
    failUnless(
      artifactLock.byModelId[model.modelId]?.manifest.experimental === false,
      'Approved models must not use experimental artifacts: ' + model.modelId + '.'
    );
  const types = renderTypeFiles(models);
  const outputs: readonly (readonly [string, string])[] = [
    [path.join(catalogRoot, 'artifacts.lock.json'), renderJson(artifactLock)],
    [path.join(catalogRoot, 'index.generated.ts'), renderCatalogModule()],
    [path.join(catalogRoot, 'types.generated.d.ts'), types.types],
    [path.join(catalogRoot, 'index.generated.d.ts'), types.entry],
    [path.join(catalogRoot, 'public-catalog.generated.ts'), renderPublicCatalogModule(approvedModels, artifactLock)],
    [path.join(catalogRoot, 'public-adapters.generated.ts'), renderPublicAdapterLoaders(approvedModels)],
    [path.join(catalogRoot, 'public-load-options.generated.ts'), renderPublicModelLoadOptions(approvedModels)],
    [path.join(packageRoot, 'src/curated/public-model-id.generated.d.ts'), renderPublicModelIdType(approvedModels)]
  ];
  await writeOutputs(outputs, process.argv.includes('--check'));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main();
}

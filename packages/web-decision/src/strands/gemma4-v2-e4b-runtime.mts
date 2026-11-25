import {parseJson, type AssetFileManifest, type AssetFileMetadata} from '../assets.js';
import {WebDecisionError} from '../kev.js';
import {loadGemma4V2BindingsFromManifests} from './gemma4-v2-bindings.mjs';
import {createGemma4V2ImageInserter} from './gemma4-v2-image-runner.mjs';
import {
  loadGemma4V2ProfileModel,
  validateGemma4V2LoadOptions,
  type Gemma4V2LoaderOptions
} from './gemma4-v2-loader.mjs';
import {gemma4V2E4B, gemma4V2GraphFamilies} from './gemma4-v2-profile.mjs';
import {createGemma4V2RunnerFactory} from './gemma4-v2-runner-factory.mjs';
import {openGemma4V2ProfileSource} from './gemma4-v2-source.mjs';
import {queryTiledSplitGraphs} from './gemma4-v2-split-adapter.mjs';
import {loadGemma4V2VisionBindingsFromManifests, loadGemma4V2VisionWeights} from './gemma4-v2-vision-bindings.mjs';
import {gemma4V2ArtifactUrl, readGemma4V2Artifact} from './gemma4-v2-artifact.mjs';

export const GEMMA4_V2_E4B_MODEL = 'strands-decider-e4b-gemma4-v2-2611';
export const GEMMA4_V2_E4B_MANIFEST = Object.freeze({
  name: 'gemma4-v2-e4b.json',
  bytes: 1908,
  sha256: '5265c97c86cd3663bb878a1b960b273df06d31fc3691fed3ec05165e747079ec'
});
const CHECKPOINT_SHA256 = '125f1bb17ddcc6806b706675840d706b1fbdef9f75a001ee536ab1657e9d5cfd';
const CHECKPOINT_BYTES = 15992595884;
type Inventory = Parameters<typeof openGemma4V2ProfileSource>[0];

export type Gemma4V2E4BPackage = Readonly<{
  base: URL;
  manifest: AssetFileMetadata;
  urls?: Readonly<Record<string, string>>;
}>;

type LoadSeams = Pick<Parameters<typeof loadGemma4V2ProfileModel>[1], 'createRunner' | 'imagePreparer' | 'openSource'>;

export function verifyGemma4V2E4BManifest(value: unknown): AssetFileManifest {
  const item = value as Partial<AssetFileManifest> & {
    format?: string;
    repository?: string;
    revision?: string;
    checkpointSha256?: string;
    checkpointVerification?: Readonly<{method: string; bytes: number}>;
  };
  if (
    item?.format !== 'web-decision-gemma4-e4b-v2-development-v1' ||
    item.repository !== gemma4V2E4B.repository ||
    item.revision !== gemma4V2E4B.revision ||
    item.checkpointSha256 !== CHECKPOINT_SHA256 ||
    item.checkpointVerification?.method !== 'complete-sha256' ||
    item.checkpointVerification?.bytes !== CHECKPOINT_BYTES ||
    !item.files
  )
    throw new WebDecisionError('INVALID_ASSET', 'Unexpected Gemma E4B graph manifest.');
  return {files: item.files};
}

function requiredFile(manifest: AssetFileManifest, name: string) {
  const file = manifest.files[name];
  if (!file || !Number.isSafeInteger(file.bytes) || file.bytes < 1 || !/^[0-9a-f]{64}$/u.test(file.sha256))
    throw new WebDecisionError('INVALID_ASSET', `Invalid Gemma E4B graph file pin: ${name}`);
  return file;
}

/** Bind a deployment to its pinned artifact set. */
export function loadGemma4V2E4BRuntime(options: Gemma4V2LoaderOptions, packageAssets: Gemma4V2E4BPackage) {
  return openGemma4V2E4BPackage(options, packageAssets);
}

/** Internal CPU test seam for the runtime and range transport. Package pins are always verified. */
export async function openGemma4V2E4BPackage(
  options: Gemma4V2LoaderOptions,
  packageAssets: Gemma4V2E4BPackage,
  seams?: LoadSeams
) {
  validateGemma4V2LoadOptions(options);
  options.signal?.throwIfAborted();
  const base = packageAssets.base;
  const readOptions = {cache: options.cache, offline: options.offline, signal: options.signal};
  const {name} = GEMMA4_V2_E4B_MANIFEST;
  const namedAsset = (name: string, metadata: AssetFileMetadata) => {
    const url = packageAssets.urls?.[name];
    return url === undefined ? {base, name, metadata} : gemma4V2ArtifactUrl(new URL(url, base), name, metadata, base);
  };
  const manifestAsset = namedAsset(name, packageAssets.manifest);
  const raw = await readGemma4V2Artifact(manifestAsset, readOptions);
  const manifest = verifyGemma4V2E4BManifest(parseJson(raw, name));
  const asset = (filename: string) => namedAsset(filename, requiredFile(manifest, filename));
  const sourcePin = asset('source-inventory.json').metadata.sha256;
  const decoderPin = asset('decoder-bindings.json').metadata.sha256;
  const visionPin = asset('vision-bindings.json').metadata.sha256;
  const assets = {
    wasm: asset('graph.wasm'),
    localFrequency: asset('rope-local.f32'),
    globalFrequency: asset('rope-global.f32'),
    scoring: asset('scoring-e4b.bin'),
    hostReadout: true as const
  };
  const loadJson = async <T,>(filename: string) =>
    parseJson(await readGemma4V2Artifact(asset(filename), readOptions), filename) as T;
  const inventory = await loadJson<Inventory>('source-inventory.json');
  if (
    inventory?.sha256 !== CHECKPOINT_SHA256 ||
    inventory.bytes !== CHECKPOINT_BYTES ||
    inventory.repository !== gemma4V2E4B.repository ||
    inventory.revision !== gemma4V2E4B.revision
  )
    throw new WebDecisionError('INVALID_ASSET', 'Unexpected Gemma E4B source checkpoint pin.');
  const [bindings, vision] = await Promise.all([
    loadJson<Parameters<typeof loadGemma4V2BindingsFromManifests>[0]>('decoder-bindings.json').then((value) =>
      loadGemma4V2BindingsFromManifests(value, decoderPin, inventory, gemma4V2E4B)
    ),
    loadJson<Parameters<typeof loadGemma4V2VisionBindingsFromManifests>[0]>('vision-bindings.json').then((value) =>
      loadGemma4V2VisionBindingsFromManifests(value, visionPin, inventory, gemma4V2E4B)
    )
  ]);
  const boundGraphs = [
    ...gemma4V2GraphFamilies(gemma4V2E4B).map((family) => bindings.sourceGraph(family)),
    ...Object.values(vision.sourceGraphs)
  ];
  if (
    boundGraphs.some(
      ({bytes, sha256}) => bytes !== assets.wasm.metadata.bytes || sha256 !== assets.wasm.metadata.sha256
    )
  )
    throw new WebDecisionError('INVALID_ASSET', 'Gemma E4B bindings refer to another graph.');
  const graphAssets = [
    assets.wasm,
    assets.localFrequency,
    assets.globalFrequency,
    manifestAsset,
    asset('source-inventory.json'),
    asset('decoder-bindings.json'),
    asset('vision-bindings.json')
  ];
  options.signal?.throwIfAborted();
  const createRunner =
    seams?.createRunner ??
    createGemma4V2RunnerFactory({
      assets,
      bindings,
      requireHardwareAdapter: true,
      splitExecution: {graphs: queryTiledSplitGraphs(gemma4V2E4B), chunkTokens: 256},
      createImageInserter: ({runtime, device, vm, source, signal}) =>
        createGemma4V2ImageInserter(runtime, device, vm, source, signal, (rt, gpu, reader, abort) =>
          loadGemma4V2VisionWeights(rt, gpu, reader, abort, vision)
        )
    });
  return loadGemma4V2ProfileModel(
    options,
    {
      createRunner,
      graphAssets,
      scoringAsset: assets.scoring,
      ...(seams?.imagePreparer ? {imagePreparer: seams.imagePreparer} : {}),
      openSource:
        seams?.openSource ??
        ((sourceOptions) => openGemma4V2ProfileSource(inventory, sourcePin, gemma4V2E4B, sourceOptions))
    },
    gemma4V2E4B,
    GEMMA4_V2_E4B_MODEL
  );
}

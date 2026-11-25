import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {copyFile, mkdir, mkdtemp, readFile, realpath, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'vite';
import {
  GEMMA4_V2_E4B_MANIFEST,
  GEMMA4_V2_E4B_MODEL,
  verifyGemma4V2E4BManifest
} from '../../../../packages/web-decision/src/strands/gemma4-v2-e4b-runtime.mts';
import {verifyArchiveInstall} from '../../../release/verify-release-evidence.ts';

const workspace = fileURLToPath(new URL('../../../../', import.meta.url));
const packageRoot = join(workspace, 'packages/web-decision');
const version = '0.0.0-gemma4-e4b-v2-private-test';
const assetDirectory = 'gemma4-e4b-v2';
const assetNames = [
  'LICENSE',
  'NOTICE',
  'decoder-bindings.json',
  'graph.wasm',
  'rope-global.f32',
  'rope-local.f32',
  'scoring-e4b.bin',
  'source-inventory.json',
  'vision-bindings.json'
];
const licenses = [
  'LICENSE',
  'TVM-LICENSE',
  'TVM-NOTICE',
  'EMSCRIPTEN-LICENSE',
  'MAGICK-WASM-LICENSE',
  'MAGICK-WASM-NOTICE',
  'JSQUASH-JPEG-LICENSE'
];
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');

export async function readE4BCandidateAssets(deployment: string) {
  const {name, bytes, sha256: digest} = GEMMA4_V2_E4B_MANIFEST;
  const manifestBytes = await readFile(join(deployment, name));
  assert.equal(manifestBytes.length, bytes, 'Unexpected E4B deployment manifest size.');
  assert.equal(sha256(manifestBytes), digest, 'Unexpected E4B deployment manifest SHA-256.');
  const {files} = verifyGemma4V2E4BManifest(JSON.parse(manifestBytes.toString('utf8')));
  assert.deepEqual(Object.keys(files).sort(), assetNames, 'Unexpected E4B deployment file list.');
  const assets = new Map<string, Buffer>([[name, manifestBytes]]);
  for (const file of assetNames) {
    const contents = await readFile(join(deployment, file));
    assert.equal(contents.length, files[file]!.bytes, `Unexpected E4B deployment size for ${file}.`);
    assert.equal(sha256(contents), files[file]!.sha256, `Unexpected E4B deployment SHA-256 for ${file}.`);
    assets.set(file, contents);
  }
  return assets;
}

async function stagePackage(staged: string, assets: Awaited<ReturnType<typeof readE4BCandidateAssets>>) {
  const dist = join(staged, 'dist');
  const entry = fileURLToPath(new URL('entry.mts', import.meta.url));
  await build({
    configFile: join(packageRoot, 'vite.config.ts'),
    root: packageRoot,
    build: {
      outDir: dist,
      emptyOutDir: true,
      rollupOptions: {output: {codeSplitting: false}},
      lib: {entry, formats: ['es'], fileName: () => 'index.js'}
    }
  });
  await Promise.all(['curated', 'kanana', assetDirectory].map((name) => mkdir(join(dist, name), {recursive: true})));
  const declarations = [
    'curated/public-types.d.ts',
    'curated/public-model-id.generated.d.ts',
    'curated/mapika2b-types.d.ts',
    'curated/strands-qwen35-candidate-types.d.ts',
    'kanana/json-float.d.ts'
  ];
  await Promise.all([
    ...declarations.map((path) => copyFile(join(packageRoot, 'src', path), join(dist, path))),
    ...licenses.map((name) => copyFile(join(packageRoot, name), join(staged, name))),
    ...Array.from(assets, ([name, bytes]) => writeFile(join(dist, assetDirectory, name), bytes)),
    copyFile(fileURLToPath(new URL('index.d.ts', import.meta.url)), join(dist, 'index.d.ts'))
  ]);
  const {dependencies} = JSON.parse(await readFile(join(packageRoot, 'package.json'), 'utf8')) as {
    dependencies: Record<string, string>;
  };
  const metadata = {
    name: 'web-decision',
    version,
    private: true,
    description: 'Private Gemma E4B v2 test candidate.',
    type: 'module',
    exports: {'.': {types: './dist/index.d.ts', import: './dist/index.js'}},
    types: './dist/index.d.ts',
    files: ['dist', ...licenses],
    dependencies
  };
  await writeFile(join(staged, 'package.json'), JSON.stringify(metadata, null, 2) + '\n');
}

function sourceIdentity() {
  const git = (args: readonly string[]) => execFileSync('git', args, {cwd: workspace, encoding: 'utf8'}).trim();
  return {commit: git(['rev-parse', 'HEAD']), clean: !git(['status', '--porcelain'])};
}

/** Build and install a private archive using only the hash-pinned E4B compiler outputs. */
export async function buildE4BCandidate(deployment: string) {
  const source = sourceIdentity();
  const assets = await readE4BCandidateAssets(deployment);
  const staging = await mkdtemp(join(tmpdir(), 'web-decision-gemma4-e4b-private-'));
  const staged = join(staging, 'package');
  try {
    await mkdir(staged);
    await stagePackage(staged, assets);
    const pack = JSON.parse(
      execFileSync('npm', ['pack', '--offline', '--ignore-scripts', '--json', '--pack-destination', staging], {
        cwd: staged,
        encoding: 'utf8'
      })
    ) as [{filename: string}];
    const archivePath = join(staging, pack[0].filename);
    const consumer = join(staging, 'consumer');
    await mkdir(consumer);
    execFileSync(
      'npm',
      ['install', archivePath, '--offline', '--ignore-scripts', '--no-audit', '--no-fund', '--prefix', consumer],
      {stdio: 'inherit'}
    );
    const installed = await realpath(join(consumer, 'node_modules/web-decision'));
    const archive = await verifyArchiveInstall(archivePath, installed);
    const metadata = JSON.parse(await readFile(join(installed, 'package.json'), 'utf8')) as {private: boolean};
    assert.equal(archive.packageVersion, version);
    assert.equal(metadata.private, true);
    await readE4BCandidateAssets(join(installed, 'dist', assetDirectory));
    assert.deepEqual(sourceIdentity(), source, 'Candidate source changed during packaging.');
    const report = {
      status: 'private-test-candidate',
      releaseApproved: false,
      modelId: GEMMA4_V2_E4B_MODEL,
      source,
      manifest: GEMMA4_V2_E4B_MANIFEST,
      archive
    };
    await writeFile(join(staging, 'report.json'), JSON.stringify(report, null, 2) + '\n');
    return report;
  } catch (cause) {
    await rm(staging, {recursive: true, force: true});
    throw cause;
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const deployment = process.argv[2];
  if (!deployment || process.argv.length !== 3) throw new Error('Usage: build.mts <verified E4B deployment directory>');
  console.log(JSON.stringify(await buildE4BCandidate(resolve(deployment)), null, 2));
}

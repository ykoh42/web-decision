import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {cp, mkdir, mkdtemp, readFile, rm, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import test from 'node:test';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {
  GEMMA4_V2_E4B_MANIFEST,
  GEMMA4_V2_E4B_MODEL
} from '../../../../packages/web-decision/src/strands/gemma4-v2-e4b-runtime.mts';
import {gemma4V2E4B} from '../../../../packages/web-decision/src/strands/gemma4-v2-profile.mts';
import {pinnedGemma4V2OfflineAssets} from '../../../../packages/web-decision/src/strands/gemma4-v2-offline.mts';
import {APPROVED_MODEL_IDS} from '../../../../packages/web-decision/src/catalog/public-catalog.generated.ts';
import {verifyArchiveInstall} from '../../../release/verify-release-evidence.ts';
import {readE4BCandidateAssets, type buildE4BCandidate} from './build.mts';

type Report = Awaited<ReturnType<typeof buildE4BCandidate>>;
const [reportPath, upstream] = process.argv.slice(2);
if (!reportPath || !upstream || process.argv.length !== 4)
  throw new Error('Usage: verify.mts <candidate report.json> <pinned upstream static files directory>');
const report = JSON.parse(await readFile(reportPath, 'utf8')) as Report;
const packageRoot = report.archive.installedRoot;
const assets = join(packageRoot, 'dist/gemma4-e4b-v2');

test('the installed E4B archive matches the private package and deployment pins', async () => {
  assert.equal(report.releaseApproved, false);
  assert.equal(report.modelId, GEMMA4_V2_E4B_MODEL);
  assert.deepEqual(report.manifest, GEMMA4_V2_E4B_MANIFEST);
  assert.deepEqual(await verifyArchiveInstall(report.archive.archivePath, packageRoot), report.archive);
  assert.equal(report.archive.packageVersion, '0.0.0-gemma4-e4b-v2-private-test');
  const metadata = JSON.parse(await readFile(join(packageRoot, 'package.json'), 'utf8')) as {private: boolean};
  assert.equal(metadata.private, true);
  assert.equal((await readE4BCandidateAssets(assets)).size, 10);
  assert.equal((APPROVED_MODEL_IDS as readonly string[]).includes(GEMMA4_V2_E4B_MODEL), false);
});

test('the deployment verifier rejects changed graph bytes at the original size', async (t) => {
  const fixture = await mkdtemp(join(tmpdir(), 'web-decision-e4b-corrupt-graph-'));
  t.after(() => rm(fixture, {recursive: true, force: true}));
  await cp(assets, fixture, {recursive: true});
  const graph = join(fixture, 'graph.wasm');
  const bytes = await readFile(graph);
  bytes[bytes.length - 1] = bytes[bytes.length - 1]! ^ 1;
  await writeFile(graph, bytes);
  await assert.rejects(readE4BCandidateAssets(fixture), /deployment SHA-256 for graph\.wasm/u);
});

test('the installed entry verifies its E4B assets before requesting a WebGPU adapter', async (t) => {
  const {listModels, loadDecisionModel} = (await import(
    pathToFileURL(report.archive.bundlePath).href
  )) as typeof import('./entry.mts');
  assert.deepEqual(listModels(), [{modelId: GEMMA4_V2_E4B_MODEL, status: 'private-test-candidate'}]);
  await assert.rejects(
    loadDecisionModel({modelId: 'strands-decider-e2b-gemma4-v2-2611'}),
    /Unsupported decision model ID/u
  );
  await assert.rejects(
    loadDecisionModel({modelId: GEMMA4_V2_E4B_MODEL, cache: false, offline: true}),
    /Invalid Gemma/u
  );

  const {artifacts: _artifacts, ...source} = pinnedGemma4V2OfflineAssets([], gemma4V2E4B);
  const allowed = new Map(
    Object.values(source).map((item) => [new URL(item.name, item.base).href, join(upstream, item.name)])
  );
  const deployment = await readE4BCandidateAssets(assets);
  for (const name of deployment.keys()) {
    if (name !== 'LICENSE' && name !== 'NOTICE') {
      const path = join(assets, name);
      allowed.set(pathToFileURL(path).href, path);
    }
  }
  const requested: string[] = [];
  t.mock.method(globalThis, 'fetch', async (input: string | URL) => {
    const url = String(input);
    requested.push(url);
    const path = allowed.get(url);
    assert.ok(path, `unexpected request ${url}`);
    return new Response(Uint8Array.from(await readFile(path)));
  });
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const requestAdapter = t.mock.fn(async (options: GPURequestAdapterOptions) => {
    assert.equal(options.powerPreference, 'high-performance');
    return null;
  });
  Object.defineProperty(globalThis, 'navigator', {configurable: true, value: {gpu: {requestAdapter}}});
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, 'navigator', descriptor);
    else Reflect.deleteProperty(globalThis, 'navigator');
  });
  const progress: {loadedBytes: number; totalBytes: number; fraction: number}[] = [];
  await assert.rejects(
    loadDecisionModel({
      modelId: GEMMA4_V2_E4B_MODEL,
      cache: false,
      maxLength: 131073,
      onProgress: (value: (typeof progress)[number]) => progress.push(value)
    }),
    /No WebGPU adapter is available/u
  );
  const staticBytes = Object.values(source).reduce((sum, item) => sum + item.metadata.bytes, 0);
  assert.equal(progress.at(-1)?.totalBytes, staticBytes);
  assert.equal(progress.at(-1)?.loadedBytes, staticBytes);
  assert.equal(progress.at(-1)?.fraction, 1);
  assert.equal(requestAdapter.mock.callCount(), 1);
  assert.deepEqual(requested.sort(), [...allowed.keys()].sort());
});

test('a strict TypeScript consumer sees only the private E4B model ID', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'web-decision-e4b-consumer-'));
  t.after(() => rm(root, {recursive: true, force: true}));
  const library = join(root, 'node_modules/web-decision');
  await mkdir(dirname(library), {recursive: true});
  await symlink(resolve(packageRoot), library, 'junction');
  await writeFile(
    join(root, 'consumer.mts'),
    `
import {loadDecisionModel, listModels, type ModelId} from 'web-decision';
const id: ModelId = 'strands-decider-e4b-gemma4-v2-2611';
const listed: ModelId = listModels()[0]!.modelId;
export async function check() {
  const model = await loadDecisionModel({modelId: id, cache: true, offline: true, maxLength: 131073});
  const result = await model.systemOne({state: 'State', questions: {q:{type:'score',instructions:'Rate',criteria:['low','high']}}, audio: null}, null);
  const returnedModel: ModelId = result.model;
  const answer = result.answers.q;
  if (answer?.type === 'score') {
    const legend: Readonly<Record<string, string>> = answer.legend;
    void legend;
  }
  await model.prepareOffline();
  await model.isOfflineReady();
  await model.releaseCachedMemory();
  await model.dispose();
  // @ts-expect-error This private package only contains E4B v2.
  await loadDecisionModel({modelId: 'strands-decider-e2b-gemma4-v2-2611'});
  // @ts-expect-error Deployment asset URLs are set by the package.
  await loadDecisionModel({modelId: id, assetsUrl: '/alternate'});
  return [listed, returnedModel];
}
`
  );
  const compiler = fileURLToPath(new URL('../../../../node_modules/typescript/bin/tsc', import.meta.url));
  for (const [module, resolution] of [
    ['ESNext', 'Bundler'],
    ['NodeNext', 'NodeNext']
  ]) {
    execFileSync(
      process.execPath,
      [
        compiler,
        '--strict',
        '--exactOptionalPropertyTypes',
        '--noUncheckedIndexedAccess',
        '--noEmit',
        '--target',
        'ES2022',
        '--module',
        module!,
        '--moduleResolution',
        resolution!,
        'consumer.mts'
      ],
      {cwd: root, stdio: 'inherit'}
    );
  }
});

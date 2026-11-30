import {mkdtemp, readFile, realpath, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {chromium, expect, test, type BrowserContext} from '@playwright/test';
import {archiveIdentity, cleanSourceCommit, sha256} from '../../scripts/release/curated-gpu-evidence.mjs';
import {verifyArchiveInstall} from '../../scripts/release/verify-release-evidence.ts';
import {routeGemmaExactArchive, verifyGemmaArchiveResources} from './gemma-v2-exact-archive-page.mjs';
import {routeE4BV1LocalCheckpoints} from './gemma-v1-e4b-local-checkpoints.mjs';
import {readHardwareReport} from './mapika2b-hardware.mts';
import {
  e4bWeightBytes,
  readE4BResources,
  resourceFailure,
  watchE4BResources
} from './gemma-v1-e4b-persistent-resources.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const modelId = 'strands-decider-e4b-gemma4-v1-2610';

type Session = {
  prepareOffline(options: {onProgress(progress: unknown): void}): Promise<void>;
  isOfflineReady(): Promise<boolean>;
  dispose(): Promise<void>;
};
type Api = {loadDecisionModel(options: {modelId: string; cache: true}): Promise<Session>};

function required(name: string) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing ${name}.`);
  return value;
}

test('prepares E4B v1 offline cache from verified local checkpoint ranges', async ({baseURL}, info) => {
  test.skip(process.env.WEB_DECISION_E4BV1_PERSISTENT_SEED !== '1', 'Enable the real persistent seed explicitly.');
  test.setTimeout(3 * 60 * 60_000);
  if (!baseURL) throw new Error('A stable local test origin is required.');
  const archivePath = resolve(required('WEB_DECISION_E4BV1_ARCHIVE'));
  const installedPath = resolve(required('WEB_DECISION_E4BV1_INSTALLED'));
  const profileRoot = await realpath(required('WEB_DECISION_E4BV1_PROFILE_ROOT'));
  const receiptPath = resolve(required('WEB_DECISION_E4BV1_SEED_RECEIPT'));
  const expectedSha = required('WEB_DECISION_E4BV1_ARCHIVE_SHA256');
  expect(expectedSha).toMatch(/^[a-f0-9]{64}$/u);
  const before = await readE4BResources(profileRoot);
  const initialFailure = resourceFailure(before, e4bWeightBytes);
  if (initialFailure) throw new Error(initialFailure);
  const commit = cleanSourceCommit(root);
  const archive = await verifyArchiveInstall(archivePath, installedPath);
  expect(archive.archiveSha256).toBe(expectedSha);
  const profile = await mkdtemp(join(profileRoot, 'web-decision-e4b-v1-seed-'));
  console.log(`E4BV1_SEED_PROFILE ${profile}`);
  let context: BrowserContext | undefined;
  let local: Awaited<ReturnType<typeof routeE4BV1LocalCheckpoints>> | undefined;
  const watchdog = watchE4BResources(profileRoot, async () => {
    await context?.close();
  });
  try {
    context = await chromium.launchPersistentContext(profile, {
      headless: process.env.WEB_DECISION_REAL_GPU_HEADLESS === '1',
      channel: 'chromium',
      args: ['--enable-unsafe-webgpu', '--disable-background-networking'],
      ignoreDefaultArgs: ['--enable-unsafe-swiftshader'],
      serviceWorkers: 'block'
    });
    const page = await context.newPage();
    const hardware = await readHardwareReport(page);
    expect(hardware.status).toBe('Hardware accelerated');
    expect(hardware.renderer).toBeTruthy();
    local = await routeE4BV1LocalCheckpoints(context, archive.installedRoot, {
      base: required('WEB_DECISION_E4BV1_BASE'),
      adapter: required('WEB_DECISION_E4BV1_ADAPTER'),
      head: required('WEB_DECISION_E4BV1_HEAD')
    });
    const exact = await routeGemmaExactArchive(context, baseURL, archive.installedRoot, archive.archiveFiles);
    const pageErrors: string[] = [];
    page.on('pageerror', (error) => pageErrors.push(error.message));
    page.on('console', (message) => {
      if (message.type() === 'log') console.log(`[browser] ${message.text()}`);
    });
    await page.goto(exact.url());
    const browser = await page.evaluate(() => navigator.userAgent);
    const observed = await page.evaluate(
      async ({id}) => {
        const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
        if (!adapter || adapter.info.isFallbackAdapter) throw new Error('A physical WebGPU adapter is required.');
        const api = (window as unknown as {webDecision: Api}).webDecision;
        const storageBefore = await navigator.storage.estimate();
        const session = await api.loadDecisionModel({modelId: id, cache: true});
        let last = 0;
        let progress: unknown = null;
        try {
          await session.prepareOffline({
            onProgress(value) {
              progress = value;
              const loaded = (value as {loadedBytes?: unknown}).loadedBytes;
              if (typeof loaded === 'number' && (loaded - last >= 256 * 1024 ** 2 || loaded === 16_426_996_404)) {
                last = loaded;
                console.log(`E4BV1_SEED_PROGRESS ${JSON.stringify(value)}`);
              }
            }
          });
          const ready = await session.isOfflineReady();
          return {
            ready,
            progress,
            storageBefore,
            storageAfter: await navigator.storage.estimate(),
            adapter: {
              vendor: adapter.info.vendor,
              architecture: adapter.info.architecture,
              fallback: adapter.info.isFallbackAdapter,
              maxBufferSize: adapter.limits.maxBufferSize,
              maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize
            }
          };
        } finally {
          await session.dispose();
        }
      },
      {id: modelId}
    );
    watchdog.assertHealthy();
    expect(observed.ready).toBe(true);
    expect(pageErrors).toEqual([]);
    const served = exact.evidence();
    await verifyGemmaArchiveResources(archive.installedRoot, archive.archiveFiles, served.served, [
      'dist/index.js',
      'dist/gemma4-v1-e4b/graph.wasm'
    ]);
    const sources = local.evidence();
    await local.close();
    local = undefined;
    await context.close();
    context = undefined;
    expect(cleanSourceCommit(root)).toBe(commit);
    const finalArchive = await verifyArchiveInstall(archivePath, installedPath);
    expect(archiveIdentity(finalArchive)).toEqual(archiveIdentity(archive));
    watchdog.assertHealthy();
    const receipt = {
      status: 'completed-verified-local-checkpoint-seed',
      releaseApproved: false,
      sourceCommit: commit,
      producerSha256: sha256(await readFile(fileURLToPath(import.meta.url))),
      archive: archiveIdentity(archive),
      modelId,
      profile: await realpath(profile),
      origin: new URL(baseURL).origin,
      browser,
      hardware,
      observed,
      sources,
      served,
      wholeCheckpointOnlineDownloadVerified: false,
      scope:
        'Verified local checkpoint range responses populated a persistent browser profile; remote transfer and offline restart are not proven by this seed.'
    };
    await writeFile(receiptPath, JSON.stringify(receipt, null, 2) + '\n', {flag: 'wx'});
    await info.attach('e4b-v1-local-seed.json', {
      contentType: 'application/json',
      body: Buffer.from(JSON.stringify(receipt))
    });
    console.log(`E4BV1_SEED_RECEIPT ${receiptPath}`);
  } catch (error) {
    watchdog.assertHealthy();
    throw error;
  } finally {
    watchdog.stop();
    try {
      await local?.close();
    } finally {
      await context?.close();
    }
  }
});

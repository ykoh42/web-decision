import {execFileSync} from 'node:child_process';
import {lstat, mkdtemp, readFile, realpath, rmdir, unlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {basename, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {chromium, expect, test, type BrowserContext, type Page} from '@playwright/test';
import {archiveIdentity, cleanSourceCommit, sha256} from '../../scripts/release/curated-gpu-evidence.mjs';
import {verifyArchiveInstall} from '../../scripts/release/verify-release-evidence.ts';
import {routeGemmaExactArchive, verifyGemmaArchiveResources} from './gemma-v2-exact-archive-page.mjs';
import {readE4BV1Inventory} from './gemma-v1-e4b-local-checkpoints.mjs';
import {readE4BResources, resourceFailure, watchE4BResources} from './gemma-v1-e4b-persistent-resources.mjs';
import {assertE4BLocalSeedCoverage} from './gemma-v1-e4b-seed-proof.mjs';
import {forbiddenOfflineRequest} from './gemma-v1-e4b-offline-traffic.mjs';
import {readHardwareReport} from './mapika2b-hardware.mts';

const root = fileURLToPath(new URL('../../', import.meta.url));
const modelId = 'strands-decider-e4b-gemma4-v1-2610';
const requestPath = 'scripts/strands/gemma4_v1_e4b/e4b_reference_requests.json';

type Seed = {
  status: string;
  releaseApproved: boolean;
  sourceCommit: string;
  producerSha256: string;
  modelId: string;
  profile: string;
  origin: string;
  archive: {sha256: string};
  observed: {ready: boolean};
  sources: unknown;
  wholeCheckpointOnlineDownloadVerified: boolean;
};
type Response = {model: string; usage: unknown; answers: Record<string, unknown>};
type Session = {
  isOfflineReady(): Promise<boolean>;
  systemOne(request: unknown): Promise<Response>;
  releaseCachedMemory(): Promise<void>;
  dispose(): Promise<void>;
};
type Api = {loadDecisionModel(options: {modelId: string; cache: true; offline: true}): Promise<Session>};

declare global {
  interface Window {
    e4bOfflineGpu?: {errors: string[]; losses: string[]; shaders: Promise<void>[]};
  }
}

function required(name: string) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing ${name}.`);
  return value;
}

function digest(value: string) {
  expect(value).toMatch(/^[a-f0-9]{64}$/u);
  return value;
}

function verifySeedProducer(seed: Seed) {
  expect(seed.sourceCommit).toMatch(/^[a-f0-9]{40}$/u);
  const path = `${seed.sourceCommit}:tests/browser/gemma-v1-e4b-persistent-seed.spec.ts`;
  const producer = execFileSync('git', ['show', path], {cwd: root});
  expect(sha256(producer)).toBe(digest(seed.producerSha256));
  execFileSync('git', ['merge-base', '--is-ancestor', seed.sourceCommit, 'HEAD'], {cwd: root});
}

async function loadSeed(path: string, expectedSha: string, origin: string, installed: string) {
  const bytes = await readFile(path);
  expect(sha256(bytes)).toBe(digest(expectedSha));
  const seed = JSON.parse(bytes.toString()) as Seed;
  expect(seed.status).toBe('completed-verified-local-checkpoint-seed');
  expect(seed.releaseApproved).toBe(false);
  expect(seed.modelId).toBe(modelId);
  expect(seed.origin).toBe(origin);
  expect(seed.observed.ready).toBe(true);
  expect(seed.wholeCheckpointOnlineDownloadVerified).toBe(false);
  digest(seed.archive.sha256);
  verifySeedProducer(seed);
  const inventories = await Promise.all(
    (['base', 'adapter', 'head'] as const).map(async (role) =>
      readE4BV1Inventory(
        role,
        await readFile(join(installed, 'assets/strands-gemma4-v1-e4b', `${role}.inventory.json`))
      )
    )
  );
  const localCoverage = assertE4BLocalSeedCoverage(seed.sources, inventories);
  const profile = await realpath(seed.profile);
  expect(profile).toBe(seed.profile);
  expect(basename(profile)).toMatch(/^web-decision-e4b-v1-seed-[a-zA-Z0-9]+$/u);
  const profileInfo = await lstat(profile);
  expect(profileInfo.isDirectory() && !profileInfo.isSymbolicLink()).toBe(true);
  return {seed, localCoverage, sha256: sha256(bytes), profile};
}

async function monitorGpu(page: Page) {
  await page.addInitScript(() => {
    const observations: NonNullable<Window['e4bOfflineGpu']> = {errors: [], losses: [], shaders: []};
    window.e4bOfflineGpu = observations;
    const gpu = navigator.gpu;
    if (!gpu) return;
    const requestAdapter = gpu.requestAdapter.bind(gpu);
    gpu.requestAdapter = async (options) => {
      const adapter = await requestAdapter(options);
      if (!adapter) return adapter;
      const requestDevice = adapter.requestDevice.bind(adapter);
      adapter.requestDevice = async (descriptor) => {
        const device = await requestDevice(descriptor);
        let destroyed = false;
        const destroy = device.destroy.bind(device);
        device.destroy = () => {
          destroyed = true;
          destroy();
        };
        device.addEventListener('uncapturederror', (event) => {
          observations.errors.push(event.error.message);
          event.preventDefault();
        });
        void device.lost.then((event) => {
          if (!destroyed) observations.losses.push(`${event.reason}: ${event.message}`);
        });
        const createShaderModule = device.createShaderModule.bind(device);
        device.createShaderModule = (shader) => {
          const module = createShaderModule(shader);
          observations.shaders.push(
            module.getCompilationInfo().then((result) => {
              for (const item of result.messages) if (item.type === 'error') observations.errors.push(item.message);
            })
          );
          return module;
        };
        return device;
      };
      return adapter;
    };
  });
}

async function captureComparison(result: Response, referencePath: string, referenceSha: string) {
  const original = await readFile(referencePath);
  expect(sha256(original)).toBe(digest(referenceSha));
  const temporary = await mkdtemp(join(tmpdir(), 'web-decision-e4b-v1-compare-'));
  const capture = join(temporary, 'capture.json');
  try {
    await writeFile(capture, JSON.stringify({cases: [{name: 'mixed', response: result}]}), {flag: 'wx'});
    const output = execFileSync(
      process.env.WEB_DECISION_E4BV1_COMPARE_PYTHON ?? 'python3',
      [
        join(root, 'scripts/strands/gemma4_v1_e4b/e4b_compare_reference.py'),
        join(root, requestPath),
        capture,
        referencePath
      ],
      {cwd: root, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024}
    );
    const comparison = JSON.parse(output) as {status: string; releaseApproved: boolean};
    expect(comparison.status).toBe('measured-not-release-approved');
    expect(comparison.releaseApproved).toBe(false);
    return comparison;
  } finally {
    await unlink(capture).catch(() => {});
    await rmdir(temporary).catch(() => {});
  }
}

test('restarts E4B v1 persistent profile and runs offline from the exact installed package', async ({
  baseURL
}, info) => {
  test.skip(process.env.WEB_DECISION_E4BV1_PERSISTENT_OFFLINE !== '1', 'Enable the real offline test explicitly.');
  test.setTimeout(3 * 60 * 60_000);
  if (!baseURL) throw new Error('A stable local test origin is required.');
  const origin = new URL(baseURL).origin;
  const archivePath = resolve(required('WEB_DECISION_E4BV1_ARCHIVE'));
  const installedPath = resolve(required('WEB_DECISION_E4BV1_INSTALLED'));
  const receiptPath = resolve(required('WEB_DECISION_E4BV1_OFFLINE_RECEIPT'));
  const sourceCommit = cleanSourceCommit(root);
  const archive = await verifyArchiveInstall(archivePath, installedPath);
  expect(archive.archiveSha256).toBe(digest(required('WEB_DECISION_E4BV1_ARCHIVE_SHA256')));
  const seed = await loadSeed(
    required('WEB_DECISION_E4BV1_SEED_RECEIPT'),
    required('WEB_DECISION_E4BV1_SEED_SHA256'),
    origin,
    archive.installedRoot
  );
  const initialFailure = resourceFailure(await readE4BResources(seed.profile), 0);
  if (initialFailure) throw new Error(initialFailure);
  const fixtures = JSON.parse((await readFile(join(root, requestPath))).toString()) as Array<{
    name: string;
    request: unknown;
  }>;
  const fixture = fixtures.find(({name}) => name === 'mixed');
  if (!fixture) throw new Error('Missing mixed original request.');
  let context: BrowserContext | undefined;
  const watchdog = watchE4BResources(seed.profile, async () => {
    await context?.close();
  });
  try {
    context = await chromium.launchPersistentContext(seed.profile, {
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
    await monitorGpu(page);
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    const exact = await routeGemmaExactArchive(context, origin, archive.installedRoot, archive.archiveFiles);
    await page.goto(exact.url());
    const browser = await page.evaluate(() => navigator.userAgent);
    await context.setOffline(true);
    expect(await page.evaluate(() => navigator.onLine)).toBe(false);
    const forbiddenRequests: string[] = [];
    context.on('request', (request) => {
      const forbidden = forbiddenOfflineRequest(request.url(), origin);
      if (forbidden) forbiddenRequests.push(forbidden);
    });
    const observed = await page.evaluate(
      async ({id, input}) => {
        const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
        if (!adapter || adapter.info.isFallbackAdapter) throw new Error('A physical WebGPU adapter is required.');
        const api = (window as unknown as {webDecision: Api}).webDecision;
        const session = await api.loadDecisionModel({modelId: id, cache: true, offline: true});
        try {
          const ready = await session.isOfflineReady();
          if (!ready) throw new Error('Persistent offline cache is incomplete.');
          const result = await session.systemOne(input);
          await session.releaseCachedMemory();
          return {
            ready,
            result,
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
      {id: modelId, input: fixture.request}
    );
    watchdog.assertHealthy();
    expect(observed.ready).toBe(true);
    expect(observed.result.model).toBe(modelId);
    expect(errors).toEqual([]);
    expect(forbiddenRequests).toEqual([]);
    const gpu = await page.evaluate(async () => {
      const events = window.e4bOfflineGpu!;
      const shaders = await Promise.allSettled(events.shaders);
      return {
        errors: events.errors,
        losses: events.losses,
        rejectedShaders: shaders.filter((item) => item.status === 'rejected').length
      };
    });
    expect(gpu).toEqual({errors: [], losses: [], rejectedShaders: 0});
    const comparison = await captureComparison(
      observed.result,
      resolve(required('WEB_DECISION_E4BV1_ORIGINAL_REFERENCE')),
      required('WEB_DECISION_E4BV1_ORIGINAL_SHA256')
    );
    const served = exact.evidence();
    await verifyGemmaArchiveResources(archive.installedRoot, archive.archiveFiles, served.served, ['dist/index.js']);
    await context.close();
    context = undefined;
    expect(cleanSourceCommit(root)).toBe(sourceCommit);
    const finalArchive = await verifyArchiveInstall(archivePath, installedPath);
    expect(archiveIdentity(finalArchive)).toEqual(archiveIdentity(archive));
    watchdog.assertHealthy();
    const receipt = {
      status: 'completed-local-seeded-offline-restart',
      releaseApproved: false,
      sourceCommit,
      producerSha256: sha256(await readFile(fileURLToPath(import.meta.url))),
      archive: archiveIdentity(archive),
      modelId,
      seedSha256: seed.sha256,
      seedSourceCommit: seed.seed.sourceCommit,
      seedArchiveSha256: seed.seed.archive.sha256,
      sameArchiveAsSeed: seed.seed.archive.sha256 === archive.archiveSha256,
      localCoverage: seed.localCoverage,
      browser,
      hardware,
      observed,
      gpu,
      pageErrors: errors,
      forbiddenRequests,
      served,
      comparison,
      wholeCheckpointOnlineDownloadVerified: false,
      scope:
        'Browser restarted the verified local-seeded profile, loaded the installed archive and inferred with network offline. Remote checkpoint delivery is not proven.'
    };
    await writeFile(receiptPath, JSON.stringify(receipt, null, 2) + '\n', {flag: 'wx'});
    await info.attach('e4b-v1-offline-restart.json', {
      contentType: 'application/json',
      body: Buffer.from(JSON.stringify(receipt))
    });
    console.log(`E4BV1_OFFLINE_RECEIPT ${receiptPath}`);
  } catch (error) {
    watchdog.assertHealthy();
    throw error;
  } finally {
    watchdog.stop();
    await context?.close();
  }
});

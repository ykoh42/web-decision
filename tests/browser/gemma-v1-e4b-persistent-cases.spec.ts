import {randomUUID} from 'node:crypto';
import {link, lstat, readFile, realpath, unlink, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {chromium, expect, test, type BrowserContext, type Page} from '@playwright/test';
import {archiveIdentity, cleanSourceCommit, sha256} from '../../scripts/release/curated-gpu-evidence.mjs';
import {verifyArchiveInstall} from '../../scripts/release/verify-release-evidence.ts';
import {routeGemmaExactArchive, verifyGemmaArchiveResources} from './gemma-v2-exact-archive-page.mjs';
import {e4bCasePlan, type CaseFixture, type CaseUnit} from './gemma-v1-e4b-case-plan.mjs';
import {
  assertCompletedE4BCase,
  shouldReleaseE4BMemory,
  type CaseIdentity,
  type CaseRecord
} from './gemma-v1-e4b-case-record.mjs';
import {forbiddenOfflineRequest} from './gemma-v1-e4b-offline-traffic.mjs';
import {readE4BResources, resourceFailure, watchE4BResources} from './gemma-v1-e4b-persistent-resources.mjs';
import {
  captureComparison,
  digest,
  loadSeed,
  monitorGpu,
  required,
  type E4BApi,
  type E4BResponse,
  type E4BSession
} from './gemma-v1-e4b-persistent-support.mjs';
import {readHardwareReport} from './mapika2b-hardware.mts';

const root = fileURLToPath(new URL('../../', import.meta.url));
const modelId = 'strands-decider-e4b-gemma4-v1-2610';
const fixturePath = 'scripts/strands/gemma4_v1_e4b/e4b_reference_requests.json';

declare global {
  interface Window {
    e4bCaseSession?: E4BSession;
  }
}

function optionalIndex(name: string) {
  const raw = process.env[name];
  if (raw === undefined) return undefined;
  if (!/^\d+$/u.test(raw)) throw new Error(`${name} must be a non-negative integer.`);
  return Number(raw);
}

async function original(unit: CaseUnit, referenceRoot: string, hashes: Record<string, string>) {
  if (unit.tokenCount) return null;
  const name = `${unit.caseName}.json`;
  const path = join(referenceRoot, name);
  const expected = digest(hashes[name]!);
  expect(sha256(await readFile(path))).toBe(expected);
  return {path, sha256: expected};
}

async function compareUnit(unit: CaseUnit, response: E4BResponse, reference: {path: string; sha256: string} | null) {
  if (!reference) return {status: 'boundary-not-numeric', releaseApproved: false as const};
  return captureComparison(response, reference.path, reference.sha256, {
    name: unit.caseName,
    ...(unit.selection ? {selection: unit.selection, request: unit.request} : {})
  });
}

async function atomicRecord(path: string, record: unknown) {
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    await writeFile(temporary, JSON.stringify(record, null, 2) + '\n', {flag: 'wx'});
    await link(temporary, path);
  } finally {
    await unlink(temporary).catch(() => {});
  }
}

async function assertFreshSummary(path: string) {
  try {
    await lstat(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return;
    throw error;
  }
  throw new Error('The case summary path already exists.');
}

async function readExisting(
  path: string,
  identity: CaseIdentity,
  unit: CaseUnit,
  reference: {path: string; sha256: string} | null
) {
  let data: Buffer;
  try {
    data = await readFile(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null;
    throw error;
  }
  const record = assertCompletedE4BCase(JSON.parse(data.toString()), identity, unit);
  if (record.outcome.kind === 'result')
    expect(record.comparison).toEqual(await compareUnit(unit, record.outcome.result as E4BResponse, reference));
  return {record, sha256: sha256(data)};
}

async function gpuState(page: Page) {
  return page.evaluate(async () => {
    const events = window.e4bOfflineGpu!;
    const shaders = await Promise.allSettled(events.shaders);
    return {
      errors: events.errors,
      losses: events.losses,
      rejectedShaders: shaders.filter((item) => item.status === 'rejected').length
    };
  });
}

async function evaluateUnit(page: Page, unit: CaseUnit) {
  return page.evaluate(
    async ({input, expected}) => {
      try {
        return {kind: 'result' as const, result: await window.e4bCaseSession!.systemOne(input)};
      } catch (error) {
        if (expected !== 'context-overflow') throw error;
        const value = error as {code?: unknown; message?: unknown};
        return {kind: 'context-overflow' as const, code: String(value.code), message: String(value.message)};
      }
    },
    {input: unit.request, expected: unit.expected}
  );
}

async function inspectOutcome(
  unit: CaseUnit,
  outcome: Awaited<ReturnType<typeof evaluateUnit>>,
  reference: {path: string; sha256: string} | null
) {
  if (outcome.kind === 'result') {
    expect(unit.expected).toBe('result');
    expect(outcome.result.model).toBe(modelId);
    expect(Object.keys(outcome.result.answers)).toEqual(Object.keys(unit.request.questions));
    if (unit.tokenCount) expect(outcome.result.usage).toEqual({input_tokens: unit.tokenCount, output_tokens: 1});
    if (unit.expectedUsage) expect(outcome.result.usage).toEqual(unit.expectedUsage);
    return compareUnit(unit, outcome.result, reference);
  }
  expect(unit.expected).toBe('context-overflow');
  expect(outcome.code).toBe('INVALID_INPUT');
  expect(outcome.message).toBe('Question q exceeds the 4096-token context window.');
  return {status: 'boundary-not-numeric', releaseApproved: false as const};
}

type UnitRun = {
  page: Page;
  units: readonly CaseUnit[];
  existing: readonly Awaited<ReturnType<typeof readExisting>>[];
  paths: readonly string[];
  identities: readonly CaseIdentity[];
  references: readonly ({path: string; sha256: string} | null)[];
  completed: Array<{id: string; path: string; sha256: string; reused: boolean}>;
  errors: readonly string[];
  offlineRequests: readonly string[];
  hardware: unknown;
  adapter: unknown;
  watchdog: {assertHealthy(): void};
};

async function runUnits({
  page,
  units,
  existing,
  paths,
  identities,
  references,
  completed,
  errors,
  offlineRequests,
  hardware,
  adapter,
  watchdog
}: UnitRun) {
  const runId = randomUUID();
  let precedingReleasedUnitId: string | null = null;
  let previousReleases = 0;
  try {
    for (const [index, unit] of units.entries()) {
      const prior = existing[index];
      if (prior) {
        completed.push({id: unit.id, path: paths[index]!, sha256: prior.sha256, reused: true});
        console.log(`E4BV1_CASE_REUSED ${unit.id}`);
        continue;
      }
      console.log(`E4BV1_CASE_START ${unit.id}`);
      const started = Date.now();
      const outcome = await evaluateUnit(page, unit);
      const comparison = await inspectOutcome(unit, outcome, references[index]!);
      const releaseCompleted = shouldReleaseE4BMemory(identities[index]!.releaseMode, previousReleases);
      if (releaseCompleted) {
        await page.evaluate(async () => window.e4bCaseSession!.releaseCachedMemory());
        previousReleases++;
      }
      const gpu = await gpuState(page);
      expect(gpu).toEqual({errors: [], losses: [], rejectedShaders: 0});
      expect(errors).toEqual([]);
      expect(offlineRequests).toEqual([]);
      watchdog.assertHealthy();
      expect(cleanSourceCommit(root)).toBe(identities[index]!.sourceCommit);
      const record: CaseRecord & {hardware: unknown; adapter: unknown; elapsedMs: number} = {
        status: 'completed-case-unit',
        releaseApproved: false,
        identity: identities[index]!,
        unit,
        outcome,
        comparison,
        sameSessionAfterRelease: precedingReleasedUnitId !== null && outcome.kind === 'result',
        execution: {runId, precedingReleasedUnitId, releaseCompleted},
        offlineRequests: [...offlineRequests],
        gpu,
        hardware,
        adapter,
        elapsedMs: Date.now() - started
      };
      assertCompletedE4BCase(record, identities[index]!, unit);
      await atomicRecord(paths[index]!, record);
      completed.push({
        id: unit.id,
        path: paths[index]!,
        sha256: sha256(await readFile(paths[index]!)),
        reused: false
      });
      precedingReleasedUnitId = releaseCompleted ? unit.id : null;
      console.log(`E4BV1_CASE_COMPLETE ${unit.id}`);
    }
  } finally {
    await page.evaluate(async () => {
      await window.e4bCaseSession?.dispose();
      delete window.e4bCaseSession;
    });
  }
}

test('journals selected E4B v1 offline requests and resumes completed units', async ({baseURL}, info) => {
  test.skip(process.env.WEB_DECISION_E4BV1_PERSISTENT_CASES !== '1', 'Enable real offline cases explicitly.');
  test.setTimeout(6 * 60 * 60_000);
  if (!baseURL) throw new Error('A stable local origin is required.');
  const origin = new URL(baseURL).origin;
  const archivePath = resolve(required('WEB_DECISION_E4BV1_ARCHIVE'));
  const installedPath = resolve(required('WEB_DECISION_E4BV1_INSTALLED'));
  const caseDirectory = await realpath(required('WEB_DECISION_E4BV1_CASE_DIR'));
  const summaryPath = resolve(required('WEB_DECISION_E4BV1_CASE_SUMMARY'));
  await assertFreshSummary(summaryPath);
  const referenceRoot = await realpath(required('WEB_DECISION_E4BV1_REFERENCE_DIR'));
  const hashManifest = JSON.parse((await readFile(join(referenceRoot, 'SHA256.json'))).toString()) as Record<
    string,
    string
  >;
  const sourceCommit = cleanSourceCommit(root);
  const producerSha256 = sha256(await readFile(fileURLToPath(import.meta.url)));
  const archive = await verifyArchiveInstall(archivePath, installedPath);
  expect(archive.archiveSha256).toBe(digest(required('WEB_DECISION_E4BV1_ARCHIVE_SHA256')));
  const seed = await loadSeed(
    required('WEB_DECISION_E4BV1_SEED_RECEIPT'),
    required('WEB_DECISION_E4BV1_SEED_SHA256'),
    origin,
    archive.installedRoot
  );
  const failure = resourceFailure(await readE4BResources(seed.profile), 0);
  if (failure) throw new Error(failure);
  const fixtures = JSON.parse((await readFile(join(root, fixturePath))).toString()) as CaseFixture[];
  const names = required('WEB_DECISION_E4BV1_CASES')
    .split(',')
    .map((name) => name.trim());
  const batchMode = process.env.WEB_DECISION_E4BV1_BATCH_MODE ?? 'split';
  if (batchMode !== 'split' && batchMode !== 'whole') throw new Error('Invalid E4B batch mode.');
  const releaseMode = process.env.WEB_DECISION_E4BV1_RELEASE_MODE ?? 'once';
  if (releaseMode !== 'once' && releaseMode !== 'each' && releaseMode !== 'none')
    throw new Error('Invalid E4B cache release mode.');
  const units = e4bCasePlan(
    fixtures,
    names,
    optionalIndex('WEB_DECISION_E4BV1_CASE_FROM'),
    optionalIndex('WEB_DECISION_E4BV1_CASE_TO'),
    batchMode
  );
  const maxLengths = new Set(units.map((unit) => unit.maxLength ?? 4096));
  if (maxLengths.size !== 1) throw new Error('Run different context windows in separate processes.');
  const references = await Promise.all(units.map((unit) => original(unit, referenceRoot, hashManifest)));
  const identities = references.map((reference): CaseIdentity => ({
    sourceCommit,
    producerSha256,
    archiveSha256: archive.archiveSha256,
    seedSha256: seed.sha256,
    referenceSha256: reference?.sha256 ?? null,
    releaseMode
  }));
  const paths = units.map((unit) => join(caseDirectory, `${unit.id}.json`));
  const existing = await Promise.all(
    units.map((unit, i) => readExisting(paths[i]!, identities[i]!, unit, references[i]!))
  );
  let context: BrowserContext | undefined;
  const watchdog = watchE4BResources(seed.profile, async () => {
    await context?.close();
  });
  const completed: Array<{id: string; path: string; sha256: string; reused: boolean}> = [];
  try {
    if (existing.some((item) => item === null)) {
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
      const errors: string[] = [],
        offlineRequests: string[] = [];
      page.on('pageerror', (error) => errors.push(error.message));
      const exact = await routeGemmaExactArchive(context, origin, archive.installedRoot, archive.archiveFiles);
      await page.goto(exact.url());
      await context.setOffline(true);
      expect(await page.evaluate(() => navigator.onLine)).toBe(false);
      context.on('request', (request) => {
        const forbidden = forbiddenOfflineRequest(request.url(), origin);
        if (forbidden) offlineRequests.push(forbidden);
      });
      const adapter = await page.evaluate(
        async ({id, maxLength}) => {
          const gpu = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
          if (!gpu || gpu.info.isFallbackAdapter) throw new Error('A physical WebGPU adapter is required.');
          const api = (window as unknown as {webDecision: E4BApi}).webDecision;
          const session = await api.loadDecisionModel({
            modelId: id,
            cache: true,
            offline: true,
            ...(maxLength === null ? {} : {maxLength})
          });
          if (!(await session.isOfflineReady())) throw new Error('Persistent offline cache is incomplete.');
          window.e4bCaseSession = session;
          return {
            vendor: gpu.info.vendor,
            architecture: gpu.info.architecture,
            fallback: gpu.info.isFallbackAdapter,
            maxBufferSize: gpu.limits.maxBufferSize,
            maxStorageBufferBindingSize: gpu.limits.maxStorageBufferBindingSize
          };
        },
        {id: modelId, maxLength: units[0]!.maxLength ?? null}
      );
      await runUnits({
        page,
        units,
        existing,
        paths,
        identities,
        references,
        completed,
        errors,
        offlineRequests,
        hardware,
        adapter,
        watchdog
      });
      const served = exact.evidence();
      await verifyGemmaArchiveResources(archive.installedRoot, archive.archiveFiles, served.served, ['dist/index.js']);
      await context.close();
      context = undefined;
    } else {
      for (const [index, unit] of units.entries())
        completed.push({id: unit.id, path: paths[index]!, sha256: existing[index]!.sha256, reused: true});
    }
    watchdog.assertHealthy();
    expect(cleanSourceCommit(root)).toBe(sourceCommit);
    const finalArchive = await verifyArchiveInstall(archivePath, installedPath);
    expect(archiveIdentity(finalArchive)).toEqual(archiveIdentity(archive));
    const summary = {
      status: 'completed-selected-case-units',
      releaseApproved: false,
      sourceCommit,
      archive: archiveIdentity(archive),
      seedSha256: seed.sha256,
      modelId,
      selectedCases: names,
      execution: !names.includes('batch-33')
        ? 'No batch-33 request included.'
        : batchMode === 'whole'
          ? 'The batch-33 fixture is executed in one original request.'
          : 'Each batch-33 question is a separate request; no whole-batch execution is claimed.',
      completed
    };
    await writeFile(summaryPath, JSON.stringify(summary, null, 2) + '\n', {flag: 'wx'});
    await info.attach('e4b-v1-selected-cases.json', {
      contentType: 'application/json',
      body: Buffer.from(JSON.stringify(summary))
    });
    console.log(`E4BV1_CASE_SUMMARY ${summaryPath}`);
  } catch (error) {
    watchdog.assertHealthy();
    throw error;
  } finally {
    watchdog.stop();
    await context?.close();
  }
});

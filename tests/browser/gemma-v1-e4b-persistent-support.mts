import {execFileSync} from 'node:child_process';
import {lstat, mkdtemp, readFile, realpath, rmdir, unlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {basename, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, type Page} from '@playwright/test';
import {sha256} from '../../scripts/release/curated-gpu-evidence.mjs';
import {readE4BV1Inventory} from './gemma-v1-e4b-local-checkpoints.mjs';
import {assertE4BLocalSeedCoverage} from './gemma-v1-e4b-seed-proof.mjs';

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
export type E4BResponse = {model: string; usage: unknown; answers: Record<string, unknown>};
export type E4BSession = {
  isOfflineReady(): Promise<boolean>;
  systemOne(request: unknown): Promise<E4BResponse>;
  releaseCachedMemory(): Promise<void>;
  dispose(): Promise<void>;
};
export type E4BApi = {
  loadDecisionModel(options: {modelId: string; cache: true; offline: true; maxLength?: number}): Promise<E4BSession>;
};

declare global {
  interface Window {
    e4bOfflineGpu?: {errors: string[]; losses: string[]; shaders: Promise<void>[]};
  }
}

export function required(name: string) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing ${name}.`);
  return value;
}

export function digest(value: string) {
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

export async function loadSeed(path: string, expectedSha: string, origin: string, installed: string) {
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

export async function monitorGpu(page: Page) {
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

export async function captureComparison(
  result: E4BResponse,
  referencePath: string,
  referenceSha: string,
  options: {name?: string; selection?: readonly string[]; request?: unknown} = {}
) {
  const original = await readFile(referencePath);
  expect(sha256(original)).toBe(digest(referenceSha));
  const temporary = await mkdtemp(join(tmpdir(), 'web-decision-e4b-v1-compare-'));
  const capture = join(temporary, 'capture.json');
  try {
    await writeFile(
      capture,
      JSON.stringify({
        cases: [
          {
            name: options.name ?? 'mixed',
            response: result,
            ...(options.selection ? {selection: options.selection, request: options.request} : {})
          }
        ]
      }),
      {flag: 'wx'}
    );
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
    const comparison = JSON.parse(output) as {status: string; releaseApproved: false};
    expect(comparison.status).toBe('measured-not-release-approved');
    expect(comparison.releaseApproved).toBe(false);
    return comparison;
  } finally {
    await unlink(capture).catch(() => {});
    await rmdir(temporary).catch(() => {});
  }
}

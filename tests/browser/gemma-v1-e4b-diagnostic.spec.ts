import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFile, statfs} from 'node:fs/promises';
import {expect, test} from '@playwright/test';
import {routeGemmaExactArchive, verifyGemmaArchiveResources} from './gemma-v2-exact-archive-page.mjs';
import {routeE4BV1LocalCheckpoints} from './gemma-v1-e4b-local-checkpoints.mjs';

const modelId = 'strands-decider-e4b-gemma4-v1-2610';
const request = {
  state: 'The customer was charged twice for one order.',
  questions: {
    route: {
      type: 'choice',
      instructions: 'Which team should review this?',
      criteria: {billing: 'Payment issues', support: 'Other issues'}
    },
    duplicate: {type: 'noul', instructions: 'Was the customer charged twice?'},
    severity: {type: 'score', instructions: 'How severe is this issue?', criteria: ['low', 'medium', 'high']}
  }
};
const cacheProbe = {state: request.state, questions: {duplicate: request.questions.duplicate}};
type Session = {
  systemOne(input: unknown): Promise<{model: string; answers: Record<string, unknown>; usage: unknown}>;
  dispose(): Promise<void>;
};
type Api = {loadDecisionModel(options: {modelId: string; cache: boolean}): Promise<Session>};

function required(name: string) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing ${name}.`);
  return value;
}

test('runs E4B v1 from the exact diagnostic package on physical WebGPU', async ({page, baseURL}, testInfo) => {
  test.skip(process.env.WEB_DECISION_E4BV1_DIAGNOSTIC !== '1', 'Run only when real GPU diagnostics are requested.');
  test.setTimeout(45 * 60_000);
  const archive = required('WEB_DECISION_E4BV1_ARCHIVE');
  const installed = required('WEB_DECISION_E4BV1_INSTALLED');
  const input = process.env.WEB_DECISION_E4BV1_CACHE_PROBE === '1' ? cacheProbe : request;
  const expectedHash = required('WEB_DECISION_E4BV1_ARCHIVE_SHA256');
  const archiveSha256 = createHash('sha256')
    .update(await readFile(archive))
    .digest('hex');
  expect(archiveSha256).toBe(expectedHash);
  const archiveFiles = execFileSync('tar', ['-tzf', archive], {encoding: 'utf8'})
    .split('\n')
    .filter((entry) => entry.startsWith('package/') && !entry.endsWith('/'))
    .map((entry) => entry.slice('package/'.length));
  expect(baseURL).toBeTruthy();
  const context = page.context();
  const local = await routeE4BV1LocalCheckpoints(context, installed, {
    base: required('WEB_DECISION_E4BV1_BASE'),
    adapter: required('WEB_DECISION_E4BV1_ADAPTER'),
    head: required('WEB_DECISION_E4BV1_HEAD')
  });
  const assets = await routeGemmaExactArchive(context, baseURL!, installed, archiveFiles);
  let resourceError: string | undefined;
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.addInitScript(() => {
    const cacheObservations = {available: !!globalThis.caches, hits: 0, misses: 0, puts: 0, failures: [] as string[]};
    (window as unknown as {e4bCacheObservations: typeof cacheObservations}).e4bCacheObservations = cacheObservations;
    if (globalThis.Cache) {
      const match = Cache.prototype.match;
      Cache.prototype.match = async function (...args) {
        try {
          const response = await match.apply(this, args);
          if (response) cacheObservations.hits++;
          else cacheObservations.misses++;
          return response;
        } catch (error) {
          cacheObservations.failures.push(`match: ${String(error)}`);
          throw error;
        }
      };
      const put = Cache.prototype.put;
      Cache.prototype.put = async function (...args) {
        try {
          await put.apply(this, args);
          cacheObservations.puts++;
        } catch (error) {
          if (cacheObservations.failures.length < 20) cacheObservations.failures.push(`put: ${String(error)}`);
          throw error;
        }
      };
    }
    const observations: {errors: string[]; losses: string[]; shaders: Promise<void>[]} = {
      errors: [],
      losses: [],
      shaders: []
    };
    (window as unknown as {e4bGpuObservations: typeof observations}).e4bGpuObservations = observations;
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
        void device.lost.then((info) => {
          if (!destroyed) observations.losses.push(`${info.reason}: ${info.message}`);
        });
        const createShaderModule = device.createShaderModule.bind(device);
        device.createShaderModule = (shader) => {
          const module = createShaderModule(shader);
          observations.shaders.push(
            module.getCompilationInfo().then((info) => {
              for (const message of info.messages)
                if (message.type === 'error') observations.errors.push(message.message);
            })
          );
          return module;
        };
        return device;
      };
      return adapter;
    };
  });
  const watchdog = setInterval(() => {
    void statfs(installed)
      .then((fs) => {
        const memory = execFileSync('memory_pressure', {encoding: 'utf8'});
        const free = /System-wide memory free percentage:\s*(\d+)%/u.exec(memory);
        if (!free) throw new Error('Memory pressure information is unavailable.');
        if (fs.bavail * fs.bsize < 6 * 1024 ** 3) resourceError = 'Free disk space fell below 6 GiB.';
        else if (Number(free[1]) < 20) resourceError = 'System memory availability fell below 20%.';
        if (resourceError) void context.close();
      })
      .catch((error: unknown) => {
        resourceError = `Resource monitoring failed: ${String(error)}`;
        void context.close();
      });
  }, 15_000);
  let cacheWatch: ReturnType<typeof setInterval> | undefined;
  try {
    await page.goto(assets.url());
    await page.waitForFunction(() => Boolean((window as unknown as {webDecision?: unknown}).webDecision));
    cacheWatch = setInterval(() => {
      void page
        .evaluate(async () => ({
          observations: (window as unknown as {e4bCacheObservations: unknown}).e4bCacheObservations,
          storage: await navigator.storage.estimate()
        }))
        .then((state) => console.log('E4B_CACHE', JSON.stringify(state)))
        .catch(() => {});
    }, 30_000);
    const hardware = await page.evaluate(async () => {
      const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
      if (!adapter || adapter.info.isFallbackAdapter) throw new Error('A physical WebGPU adapter is required.');
      return {
        vendor: adapter.info.vendor,
        architecture: adapter.info.architecture,
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize
      };
    });
    const started = Date.now();
    const result = await page.evaluate(
      async ({id, input}) => {
        const api = (window as unknown as {webDecision: Api}).webDecision;
        const session = await api.loadDecisionModel({modelId: id, cache: true});
        try {
          return await session.systemOne(input);
        } finally {
          await session.dispose();
        }
      },
      {id: modelId, input}
    );
    expect(resourceError).toBeUndefined();
    expect(result.model).toBe(modelId);
    expect(Object.keys(result.answers)).toEqual(Object.keys(input.questions));
    if (input === request) expect(result.usage).toEqual({input_tokens: 197, output_tokens: 3});
    const gpu = await page.evaluate(async () => {
      const observed = (
        window as unknown as {e4bGpuObservations: {errors: string[]; losses: string[]; shaders: Promise<void>[]}}
      ).e4bGpuObservations;
      const shaders = await Promise.allSettled(observed.shaders);
      return {
        errors: observed.errors,
        losses: observed.losses,
        rejectedShaders: shaders.filter((item) => item.status === 'rejected').length
      };
    });
    expect(gpu).toEqual({errors: [], losses: [], rejectedShaders: 0});
    expect(pageErrors).toEqual([]);
    const cache = await page.evaluate(async () => ({
      observations: (window as unknown as {e4bCacheObservations: unknown}).e4bCacheObservations,
      storage: await navigator.storage.estimate()
    }));
    const served = assets.evidence();
    await verifyGemmaArchiveResources(installed, archiveFiles, served.served, [
      'dist/index.js',
      'dist/gemma4-v1-e4b/graph.wasm'
    ]);
    await testInfo.attach('e4b-v1-diagnostic.json', {
      contentType: 'application/json',
      body: Buffer.from(
        JSON.stringify({
          status: 'completed-diagnostic',
          releaseApproved: false,
          archiveSha256,
          modelId,
          hardware,
          request: input,
          result,
          elapsedMs: Date.now() - started,
          localSources: local.evidence(),
          served,
          gpu,
          pageErrors,
          cache,
          scope: 'Exact diagnostic package; local verified checkpoint ranges; no full remote or offline validation.'
        })
      )
    });
  } finally {
    clearInterval(watchdog);
    if (cacheWatch) clearInterval(cacheWatch);
    await local.close();
  }
});

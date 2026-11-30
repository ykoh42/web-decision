import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {open, readFile} from 'node:fs/promises';
import {join} from 'node:path';
import test from 'node:test';
import {
  E4B_V1_STATIC,
  validateE4BV1StaticAssets,
  type E4BV1StaticAssets,
  type E4BV1StaticRole
} from '../src/strands/gemma4-v1-e4b-assets.mjs';
import {decodeE4BV1Bindings} from '../src/strands/gemma4-v1-e4b-bundle.mjs';
import {createE4BV1Adapter} from '../src/strands/gemma4-v1-e4b-adapter.mjs';
import {loadE4BV1Model} from '../src/strands/gemma4-v1-e4b-loader.mjs';
import {createE4BV1OfflinePreparation} from '../src/strands/gemma4-v1-e4b-offline.mjs';
import {e4bV1SourceIdentity} from '../src/strands/gemma4-v1-e4b-source.mjs';
import type {AssetCache} from '../src/assets.js';

const names: Record<E4BV1StaticRole, string> = {
  graph: 'graph.wasm',
  bindings: 'private-bindings.json',
  baseInventory: 'base.inventory.json',
  adapterInventory: 'adapter.inventory.json',
  headInventory: 'head.inventory.json',
  tokenizer: 'tokenizer.json',
  tokenizerConfig: 'tokenizer_config.json'
};
function assets(): E4BV1StaticAssets {
  return Object.fromEntries(
    (Object.keys(names) as E4BV1StaticRole[]).map((role) => [
      role,
      {base: new URL('https://assets.invalid/'), name: names[role], metadata: {...E4B_V1_STATIC[role]}}
    ])
  ) as E4BV1StaticAssets;
}

test('all seven candidate static assets are required and copied before use', () => {
  const input = assets(),
    pinned = validateE4BV1StaticAssets(input);
  for (const role of Object.keys(names) as E4BV1StaticRole[]) {
    const missing = {...input};
    delete (missing as Partial<E4BV1StaticAssets>)[role];
    assert.throws(() => validateE4BV1StaticAssets(missing), {code: 'INVALID_ASSET'});
    assert.throws(
      () =>
        validateE4BV1StaticAssets({
          ...input,
          [role]: {...input[role], metadata: {...input[role].metadata, sha256: '0'.repeat(64)}}
        }),
      {code: 'INVALID_ASSET'}
    );
  }
  input.graph.base.pathname = '/changed/';
  assert.equal(pinned.graph.base.pathname, '/');
});

test('fixed ID adapter opens the default cache and rejects an offline cache opt-out', async () => {
  const enabled: boolean[] = [];
  let received: unknown;
  const session = {
    systemOne() {},
    releaseCachedMemory() {},
    async prepareOffline() {},
    async isOfflineReady() {
      return true;
    },
    dispose() {}
  };
  const adapter = createE4BV1Adapter(
    async (options) => {
      received = options;
      return session;
    },
    async (enabledOption) => {
      enabled.push(Boolean(enabledOption));
      return null;
    }
  );
  const model = await adapter.loadModel({}, {modelId: 'strands-decider-e4b-gemma4-v1-2610'});
  assert.deepEqual(enabled, [true]);
  assert.equal((received as {cache: unknown}).cache, null);
  assert.equal(model.modelId, 'strands-decider-e4b-gemma4-v1-2610');
  await assert.rejects(adapter.loadModel({offline: true, cache: false}, {modelId: model.modelId}), {
    code: 'INVALID_INPUT'
  });
  await assert.rejects(adapter.loadModel({}, {modelId: 'other'}), {code: 'INVALID_ASSET'});
  for (const invalid of [{maxLength: 0}, {maxBatch: 0}, {maxBatchTokens: -1}, {usePrefixCache: 'yes'}, {signal: {}}])
    await assert.rejects(adapter.loadModel(invalid, {modelId: model.modelId}), {code: 'INVALID_INPUT'});
  assert.deepEqual(enabled, [true]);
  await model.dispose();
});

test('fixed ID adapter uses the shared named browser cache by default', async () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'caches');
  const cache = {
    async match() {
      return undefined;
    },
    async put() {}
  };
  const opened: string[] = [];
  Object.defineProperty(globalThis, 'caches', {
    configurable: true,
    value: {
      async open(name: string) {
        opened.push(name);
        return cache;
      }
    }
  });
  try {
    let received: unknown;
    const adapter = createE4BV1Adapter(async (options) => {
      received = options.cache;
      return {
        systemOne() {},
        releaseCachedMemory() {},
        async prepareOffline() {},
        async isOfflineReady() {
          return false;
        },
        dispose() {}
      };
    });
    const model = await adapter.loadModel({}, {modelId: 'strands-decider-e4b-gemma4-v1-2610'});
    assert.deepEqual(opened, ['web-decision-assets-v1']);
    assert.equal(received, cache);
    await model.dispose();
  } finally {
    if (previous) Object.defineProperty(globalThis, 'caches', previous);
    else Reflect.deleteProperty(globalThis, 'caches');
  }
});

test(
  'actual candidate binding bundle and loader connect every static pin and three original sources',
  {
    skip:
      !process.env.E4B_PRIVATE_ASSETS ||
      !process.env.E4B_BASE_FILE ||
      !process.env.E4B_ADAPTER_FILE ||
      !process.env.E4B_HEAD_FILE ||
      !process.env.E4B_ORIGINAL_REFERENCE
  },
  async () => {
    const directory = process.env.E4B_PRIVATE_ASSETS!;
    const referenceRaw = await readFile(process.env.E4B_ORIGINAL_REFERENCE!);
    assert.equal(
      createHash('sha256').update(referenceRaw).digest('hex'),
      '175155669e4ca74534188cdfa0fb4dbbb580dcbdf3b1593119e74155632bb0bb'
    );
    const reference = JSON.parse(referenceRaw.toString());
    const data = new Map<string, Buffer>();
    for (const name of Object.values(names)) data.set(name, await readFile(join(directory, name)));
    const bundle = data.get(names.bindings)!;
    const decoded = await decodeE4BV1Bindings(
      bundle.buffer.slice(bundle.byteOffset, bundle.byteOffset + bundle.byteLength) as ArrayBuffer
    );
    assert.equal(decoded.layers.length, 42);
    const bad = Buffer.from(bundle);
    bad[0] = bad[0]! ^ 1;
    await assert.rejects(
      decodeE4BV1Bindings(bad.buffer.slice(bad.byteOffset, bad.byteOffset + bad.byteLength) as ArrayBuffer),
      {code: 'INVALID_ASSET'}
    );
    const files = {
      base: await open(process.env.E4B_BASE_FILE!, 'r'),
      adapter: await open(process.env.E4B_ADAPTER_FILE!, 'r'),
      head: await open(process.env.E4B_HEAD_FILE!, 'r')
    };
    const original = globalThis.fetch;
    let ranges = 0,
      disposed = 0,
      observed = 0,
      blockHeader = false,
      headerAborted = false;
    let headerStarted: (() => void) | undefined;
    globalThis.fetch = async (input, init) => {
      const url = new URL(String(input));
      if (url.host === 'assets.invalid') {
        const bytes = data.get(url.pathname.slice(1));
        assert.ok(bytes);
        return new Response(new Uint8Array(bytes));
      }
      if (blockHeader) {
        headerStarted?.();
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener(
            'abort',
            () => {
              headerAborted = true;
              reject(init.signal?.reason);
            },
            {once: true}
          );
        });
      }
      const kind = url.pathname.includes('/google/')
        ? 'base'
        : url.pathname.endsWith('/lora/adapter_model.safetensors')
          ? 'adapter'
          : 'head';
      const file = files[kind],
        size = (await file.stat()).size,
        match = /^bytes=(\d+)-(\d+)$/u.exec(new Headers(init?.headers).get('range') ?? '');
      assert.ok(match);
      ranges++;
      const start = Number(match[1]),
        end = Number(match[2]),
        bytes = new Uint8Array(end - start + 1);
      assert.equal((await file.read(bytes, 0, bytes.length, start)).bytesRead, bytes.length);
      return new Response(bytes, {status: 206, headers: {'content-range': `bytes ${start}-${end}/${size}`}});
    };
    const map = new Map<string, Response>();
    const cache = {
      async match(key: string) {
        return map.get(key)?.clone();
      },
      async put(key: string, value: Response) {
        map.set(key, value.clone());
      }
    } as unknown as AssetCache;
    try {
      blockHeader = true;
      const controller = new AbortController();
      const started = new Promise<void>((resolve) => {
        headerStarted = resolve;
      });
      const pending = loadE4BV1Model(
        {cache: null, signal: controller.signal},
        {
          assets: assets(),
          createRunner: async () => {
            throw new Error('unexpected runner');
          }
        }
      );
      await started;
      const reason = new Error('cancel header');
      controller.abort(reason);
      await assert.rejects(pending, (error) => error === reason);
      assert.equal(headerAborted, true, 'cancel should abort the in-flight checkpoint request');
      blockHeader = false;
      headerStarted = undefined;
      const progress: number[] = [];
      const loadController = new AbortController();
      let questionIndex = 0;
      const session = await loadE4BV1Model(
        {cache, signal: loadController.signal, onProgress: (item) => progress.push(item.loadedBytes)},
        {
          assets: assets(),
          createRunner: async (input) => {
            observed++;
            assert.equal(input.bindings.layers.length, 42);
            assert.equal(input.graph.byteLength, E4B_V1_STATIC.graph.bytes);
            return {
              supportsPrefixReuse: true,
              async run(state, questions, signal, usePrefixCache) {
                signal.throwIfAborted();
                assert.equal(usePrefixCache, true);
                return questions.map((question) => {
                  const expected = reference.rows[questionIndex],
                    logits = reference.logits[questionIndex++];
                  assert.deepEqual([...state, ...question.ids], expected.inputIds);
                  assert.deepEqual(
                    question.optionIndices.map((index) => index + state.length),
                    expected.optionIndices
                  );
                  assert.equal(question.answerIndex, question.ids.length - 1);
                  return logits;
                });
              },
              releaseCachedMemory() {},
              dispose() {
                disposed++;
              }
            };
          }
        }
      );
      assert.equal(session.modelId, 'strands-decider-e4b-gemma4-v1-2610');
      assert.equal(observed, 1);
      assert.equal(ranges, 3);
      assert.equal(progress.length, 7);
      assert.equal(
        progress.at(-1),
        Object.values(E4B_V1_STATIC).reduce((sum, item) => sum + item.bytes, 0)
      );
      loadController.abort(new Error('after load'));
      const decision = await session.systemOne(reference.request);
      assert.equal(questionIndex, 3);
      assert.deepEqual(decision.answers, reference.runs.default.response.answers);
      assert.deepEqual(decision.usage, reference.runs.default.response.usage);
      assert.equal(await session.isOfflineReady(), false);
      const readySources = (['base', 'adapter', 'head'] as const).map((kind) => {
        const identity = e4bV1SourceIdentity(kind);
        return {
          identity,
          weightBytes: identity.bytes,
          async hasCompleteOfflineWeights() {
            return true;
          },
          async verifyOfflineWeights() {
            return true;
          },
          async prepareWeightsOffline() {
            throw new Error('Unexpected weight preparation');
          }
        };
      });
      const staticAssets = assets();
      const readiness = createE4BV1OfflinePreparation({
        cache,
        sources: readySources,
        assets: Object.values(staticAssets),
        offline: true
      });
      assert.equal(await readiness.isOfflineReady(), true);
      for (const role of Object.keys(names) as E4BV1StaticRole[]) {
        const key = [...map.keys()].find((item) => item.includes(E4B_V1_STATIC[role].sha256));
        assert.ok(key);
        const saved = map.get(key)!;
        map.delete(key);
        assert.equal(await readiness.isOfflineReady(), false, `missing ${role} must refuse readiness`);
        map.set(key, saved);
      }
      assert.equal(await readiness.isOfflineReady(), true);
      readiness.dispose();
      await session.dispose();
      await session.dispose();
      assert.equal(disposed, 1);
      await assert.rejects(session.isOfflineReady(), {code: 'SESSION_CLOSED'});
    } finally {
      globalThis.fetch = original;
      for (const file of Object.values(files)) await file.close();
    }
  }
);

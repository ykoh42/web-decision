import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import type {AssetCache} from '../src/assets.js';
import {createE4BV1OfflinePreparation, withE4BV1OfflineSession} from '../src/strands/gemma4-v1-e4b-offline.mjs';
import {e4bV1SourceIdentity} from '../src/strands/gemma4-v1-e4b-source.mjs';

const digest = (data: Uint8Array) => createHash('sha256').update(data).digest('hex');
function fixture() {
  const content = new TextEncoder().encode('verified graph');
  const records = new Map<string, Response>();
  const cache = {
    async match(key: string) {
      return records.get(key)?.clone();
    },
    async put(key: string, value: Response) {
      records.set(key, value.clone());
    }
  } as unknown as AssetCache;
  const assets = [
    {
      base: new URL('https://example.invalid/assets/'),
      name: 'graph.wasm',
      metadata: {bytes: content.length, sha256: digest(content)}
    }
  ];
  const sources = (['base', 'adapter', 'head'] as const).map((kind) => ({
    identity: e4bV1SourceIdentity(kind),
    weightBytes: e4bV1SourceIdentity(kind).bytes,
    ready: false,
    corrupt: false,
    calls: 0,
    async hasCompleteOfflineWeights() {
      return this.ready;
    },
    async verifyOfflineWeights() {
      return this.ready && !this.corrupt;
    },
    async prepareWeightsOffline(options?: {onProgress?: (bytes: number, total: number) => void}) {
      this.calls++;
      this.ready = true;
      this.corrupt = false;
      options?.onProgress?.(this.weightBytes, this.weightBytes);
    }
  }));
  const original = globalThis.fetch;
  let network = 0;
  globalThis.fetch = async () => {
    network++;
    return new Response(content);
  };
  return {
    cache,
    assets,
    sources,
    records,
    network: () => network,
    restore: () => {
      globalThis.fetch = original;
    }
  };
}

test('prepares all three sources and pinned assets, then survives an offline restart', async () => {
  const f = fixture();
  try {
    assert.throws(() => createE4BV1OfflinePreparation({...f, sources: [f.sources[1]!, f.sources[0]!, f.sources[2]!]}), {
      code: 'INVALID_ASSET'
    });
    const first = createE4BV1OfflinePreparation(f);
    assert.equal(await first.isOfflineReady(), false);
    const progress: number[] = [];
    await first.prepareOffline({onProgress: (p) => progress.push(p.loadedBytes)});
    assert.equal(await first.isOfflineReady(), true);
    assert.deepEqual(
      f.sources.map((source) => source.calls),
      [1, 1, 1]
    );
    assert.equal(
      progress.at(-1),
      f.sources.reduce((sum, source) => sum + source.weightBytes, 0)
    );
    assert.ok(progress.every((value, index) => index === 0 || value >= progress[index - 1]!));
    first.dispose();
    const before = f.network();
    const reopened = createE4BV1OfflinePreparation({...f, offline: true});
    assert.equal(await reopened.isOfflineReady(), true);
    await reopened.prepareOffline();
    assert.equal(f.network(), before);
    f.sources[1]!.corrupt = true;
    assert.equal(await reopened.isOfflineReady(), true); // Presence only; full rehash is explicit during preparation.
    await assert.rejects(reopened.prepareOffline(), {code: 'ASSET_LOAD_FAILED'});
    assert.equal(f.network(), before);
    reopened.dispose();
    const repair = createE4BV1OfflinePreparation(f);
    await repair.prepareOffline();
    assert.deepEqual(
      f.sources.map((source) => source.calls),
      [1, 2, 1]
    );
    assert.equal(await repair.isOfflineReady(), true);
    repair.dispose();
  } finally {
    f.restore();
  }
});

test('concurrent callers share preparation while an individual cancellation stays isolated', async () => {
  const f = fixture();
  let release!: () => void, started!: () => void;
  const gate = new Promise<void>((resolve) => {
      release = resolve;
    }),
    began = new Promise<void>((resolve) => {
      started = resolve;
    });
  const first = f.sources[0]!,
    original = first.prepareWeightsOffline.bind(first);
  first.prepareWeightsOffline = async (options) => {
    started();
    await gate;
    await original(options);
  };
  try {
    const prep = createE4BV1OfflinePreparation(f),
      controller = new AbortController(),
      reason = new Error('caller stopped');
    const one = prep.prepareOffline({signal: controller.signal}),
      two = prep.prepareOffline();
    await began;
    controller.abort(reason);
    await assert.rejects(one, (error) => error === reason);
    release();
    await two;
    assert.deepEqual(
      f.sources.map((source) => source.calls),
      [1, 1, 1]
    );
    prep.dispose();
  } finally {
    release();
    f.restore();
  }
});

test('corrupt static assets fail offline and are repaired without preparing healthy weights again', async () => {
  const f = fixture();
  try {
    const online = createE4BV1OfflinePreparation(f);
    await online.prepareOffline();
    const graph = [...f.records.keys()].find((key) => key.includes(f.assets[0]!.metadata.sha256));
    assert.ok(graph);
    f.records.set(graph, new Response('tampered'));
    const networkBefore = f.network();
    const offline = createE4BV1OfflinePreparation({...f, offline: true});
    assert.equal(await offline.isOfflineReady(), false);
    await assert.rejects(offline.prepareOffline(), {code: 'ASSET_LOAD_FAILED'});
    assert.equal(f.network(), networkBefore);
    await online.prepareOffline();
    assert.equal(await online.isOfflineReady(), true);
    assert.deepEqual(
      f.sources.map((source) => source.calls),
      [1, 1, 1]
    );
    offline.dispose();
    online.dispose();
  } finally {
    f.restore();
  }
});

test('session disposal attempts both cleanup actions and rejects future preparation', async () => {
  const f = fixture();
  try {
    const prep = createE4BV1OfflinePreparation(f);
    let disposed = 0;
    const session = withE4BV1OfflineSession(
      {
        dispose() {
          disposed++;
        }
      },
      prep
    );
    await session.dispose();
    await session.dispose();
    assert.equal(disposed, 1);
    await assert.rejects(session.isOfflineReady(), {code: 'SESSION_CLOSED'});
  } finally {
    f.restore();
  }
});

test('disposing a pending offline readiness check cancels its cached asset stream', async () => {
  const f = fixture();
  let started!: () => void;
  const began = new Promise<void>((resolve) => {
    started = resolve;
  });
  let cancelled = false;
  f.cache.match = async () =>
    new Response(
      new ReadableStream({
        pull() {
          started();
          return new Promise(() => {});
        },
        cancel() {
          cancelled = true;
        }
      })
    );
  try {
    const prep = createE4BV1OfflinePreparation(f);
    const result = prep.isOfflineReady();
    await began;
    prep.dispose();
    await assert.rejects(result, {code: 'SESSION_CLOSED'});
    await Promise.resolve();
    assert.equal(cancelled, true, 'a disposed session must cancel the pending cached response body');
  } finally {
    f.restore();
  }
});

test('cancelling one offline readiness check does not cancel a concurrent check', async () => {
  const f = fixture();
  const cancelled = [false, false];
  let requests = 0,
    started!: () => void;
  const began = new Promise<void>((resolve) => {
    started = resolve;
  });
  f.cache.match = async () => {
    const index = requests++;
    return new Response(
      new ReadableStream({
        pull() {
          if (requests === 2) started();
          return new Promise(() => {});
        },
        cancel() {
          cancelled[index] = true;
        }
      })
    );
  };
  try {
    const prep = createE4BV1OfflinePreparation(f),
      controller = new AbortController();
    const first = prep.isOfflineReady(controller.signal),
      second = prep.isOfflineReady();
    await began;
    const reason = new Error('first check cancelled');
    controller.abort(reason);
    await assert.rejects(first, (error) => error === reason);
    await Promise.resolve();
    assert.deepEqual(cancelled, [true, false]);
    prep.dispose();
    await assert.rejects(second, {code: 'SESSION_CLOSED'});
    await Promise.resolve();
    assert.deepEqual(cancelled, [true, true]);
  } finally {
    f.restore();
  }
});

test('rejects missing, aliased and malformed offline dependencies', () => {
  const f = fixture();
  try {
    assert.throws(() => createE4BV1OfflinePreparation({...f, sources: [f.sources[0]!, f.sources[0]!, f.sources[2]!]}), {
      code: 'INVALID_ASSET'
    });
    assert.throws(() => createE4BV1OfflinePreparation({...f, assets: []}), {code: 'INVALID_ASSET'});
    assert.throws(
      () => createE4BV1OfflinePreparation({...f, assets: [{...f.assets[0]!, metadata: {bytes: 1, sha256: 'bad'}}]}),
      {code: 'INVALID_ASSET'}
    );
  } finally {
    f.restore();
  }
});

test('offline methods reject malformed cancellation signals before any work', async () => {
  const f = fixture();
  try {
    const prep = createE4BV1OfflinePreparation(f);
    const invalid = {} as AbortSignal;
    await assert.rejects(prep.prepareOffline({signal: invalid}), {code: 'INVALID_INPUT'});
    await assert.rejects(prep.isOfflineReady(invalid), {code: 'INVALID_INPUT'});
    assert.equal(f.network(), 0);
    prep.dispose();
  } finally {
    f.restore();
  }
});

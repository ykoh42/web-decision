import {readVerifiedAsset, type AssetCache, type AssetFileMetadata} from '../assets.js';
import {waitForAbort} from '../abort.js';
import {validateH2oSignal} from '../h2o/signal.mjs';
import {WebDecisionError} from '../kev.js';
import {createOfflinePreparation} from '../mapika2b/offline-preparation.mjs';
import {withGemma4V2Cleanup} from './gemma4-v2-cleanup.mjs';
import {e4bV1SourceIdentity} from './gemma4-v1-e4b-source.mjs';

type Asset = Readonly<{base: URL; name: string; metadata: AssetFileMetadata}>;
type Source = Readonly<{
  identity: Readonly<{
    repository: string;
    revision: string;
    file: string;
    bytes: number;
    sha256: string;
    dtype: string;
  }>;
  weightBytes: number;
  hasCompleteOfflineWeights(signal?: AbortSignal | null): Promise<boolean>;
  verifyOfflineWeights(signal?: AbortSignal | null): Promise<boolean>;
  prepareWeightsOffline(options?: {
    signal?: AbortSignal | null;
    onProgress?: (bytes: number, total: number) => void;
  }): Promise<void>;
}>;

/** Bind all three checkpoint files and every static artifact to the same offline operation. */
export function createE4BV1OfflinePreparation(
  options: Readonly<{
    cache: AssetCache;
    sources: readonly Source[];
    assets: readonly Asset[];
    offline?: boolean;
  }>
) {
  if (!options || typeof options !== 'object')
    throw new WebDecisionError('INVALID_ASSET', 'E4B offline preparation assets are incomplete.');
  const {cache, sources, assets, offline = false} = options;
  if (
    !cache ||
    !Array.isArray(sources) ||
    sources.length !== 3 ||
    new Set(sources).size !== 3 ||
    !Array.isArray(assets) ||
    !assets.length ||
    typeof offline !== 'boolean' ||
    sources.some(
      (source) =>
        !source ||
        !Number.isSafeInteger(source.weightBytes) ||
        source.weightBytes < 1 ||
        typeof source.hasCompleteOfflineWeights !== 'function' ||
        typeof source.verifyOfflineWeights !== 'function' ||
        typeof source.prepareWeightsOffline !== 'function'
    ) ||
    assets.some(
      (asset) =>
        !asset ||
        !(asset.base instanceof URL) ||
        typeof asset.name !== 'string' ||
        !asset.name ||
        !asset.metadata ||
        !Number.isSafeInteger(asset.metadata.bytes) ||
        asset.metadata.bytes < 1 ||
        !/^[a-f0-9]{64}$/u.test(asset.metadata.sha256)
    )
  )
    throw new WebDecisionError('INVALID_ASSET', 'E4B offline preparation assets are incomplete.');
  const identities = (['base', 'adapter', 'head'] as const).map(e4bV1SourceIdentity);
  if (
    sources.some((source, index) => {
      const expected = identities[index]!;
      return (
        !source.identity ||
        source.weightBytes !== expected.bytes ||
        Object.entries(expected).some(([key, value]) => source.identity[key as keyof Source['identity']] !== value)
      );
    })
  )
    throw new WebDecisionError('INVALID_ASSET', 'E4B offline sources differ from the pinned checkpoints.');
  const pinned = assets.map((asset) => ({
    base: new URL(asset.base.href),
    name: asset.name,
    metadata: {...asset.metadata}
  }));
  const selected: readonly Source[] = [...sources],
    total = selected.reduce((sum, source) => sum + source.weightBytes, 0);
  if (!Number.isSafeInteger(total)) throw new WebDecisionError('INVALID_ASSET', 'E4B offline source size is invalid.');
  const closed = new AbortController();
  let disposed = false;
  const assertOpen = () => {
    if (disposed) throw new WebDecisionError('SESSION_CLOSED', 'The E4B session is closed.');
  };
  async function readAssets(offlineOnly: boolean, signal?: AbortSignal | null) {
    for (const asset of pinned) {
      let cached = false;
      await readVerifiedAsset(asset.base, {files: {[asset.name]: asset.metadata}}, asset.name, {
        cache,
        offline: offlineOnly,
        signal,
        onCacheStatus: (value) => {
          cached = value;
        }
      });
      if (!cached) throw new WebDecisionError('ASSET_LOAD_FAILED', 'An E4B asset could not be cached.');
    }
  }
  // Check pinned static assets plus range presence. Each cached range is hashed on read;
  // prepareOffline explicitly rehashes all three checkpoints before reuse.
  async function isOfflineReady(signal?: AbortSignal | null) {
    assertOpen();
    if (signal != null) validateH2oSignal(signal);
    signal?.throwIfAborted();
    return waitForAbort(
      () =>
        waitForAbort(async () => {
          try {
            await readAssets(true, signal);
            for (const source of selected) if (!(await source.hasCompleteOfflineWeights(signal))) return false;
            return true;
          } catch (error) {
            signal?.throwIfAborted();
            if (error instanceof WebDecisionError && error.code === 'ASSET_LOAD_FAILED') return false;
            throw error;
          }
        }, closed.signal),
      signal
    );
  }
  const preparation = createOfflinePreparation(false, async (signal, onProgress) => {
    await readAssets(offline, signal);
    let loaded = 0;
    for (const source of selected) {
      signal.throwIfAborted();
      if (!(await source.verifyOfflineWeights(signal))) {
        if (offline) throw new WebDecisionError('ASSET_LOAD_FAILED', 'Verified E4B weights are not available offline.');
        await source.prepareWeightsOffline({
          signal,
          onProgress(bytes, sourceTotal) {
            if (sourceTotal !== source.weightBytes)
              throw new WebDecisionError('INVALID_ASSET', 'E4B source size changed.');
            onProgress({
              loadedBytes: loaded + bytes,
              totalBytes: total,
              fraction: (loaded + bytes) / total,
              phase: 'upstream-source'
            });
          }
        });
      }
      loaded += source.weightBytes;
      onProgress({loadedBytes: loaded, totalBytes: total, fraction: loaded / total, phase: 'upstream-source'});
    }
    if (!(await isOfflineReady(signal)))
      throw new WebDecisionError('ASSET_LOAD_FAILED', 'E4B offline assets are incomplete.');
  });
  async function prepareOffline(options: Parameters<typeof preparation.prepareOffline>[0] = {}) {
    assertOpen();
    if (
      !options ||
      typeof options !== 'object' ||
      (options.onProgress !== undefined && typeof options.onProgress !== 'function')
    )
      throw new WebDecisionError('INVALID_INPUT', 'Invalid E4B offline preparation options.');
    if (options.signal != null) validateH2oSignal(options.signal);
    await waitForAbort(() => preparation.prepareOffline(options), closed.signal);
  }
  function dispose() {
    if (disposed) return;
    disposed = true;
    closed.abort(new WebDecisionError('SESSION_CLOSED', 'The E4B session is closed.'));
    preparation.dispose();
  }
  return Object.freeze({prepareOffline, isOfflineReady, dispose});
}

/** Dispose offline preparation before its source-owning session. */
export function withE4BV1OfflineSession<T extends {dispose(): Promise<void> | void}>(
  session: T,
  offline: ReturnType<typeof createE4BV1OfflinePreparation>
) {
  let disposal: Promise<void> | undefined;
  return {
    ...session,
    prepareOffline: offline.prepareOffline,
    isOfflineReady: offline.isOfflineReady,
    dispose: () =>
      (disposal ??= withGemma4V2Cleanup(
        () => Promise.resolve().then(() => offline.dispose()),
        () => session.dispose()
      ))
  };
}

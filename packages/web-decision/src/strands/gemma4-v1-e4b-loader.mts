import {Tokenizer} from '@huggingface/tokenizers';
import type {ModelProgress} from '../curated/types.js';
import {parseJson, readVerifiedAsset, waitForAbort, type AssetCache} from '../assets.js';
import {validateH2oSignal} from '../h2o/signal.mjs';
import {WebDecisionError} from '../kev.js';
import {
  validateE4BV1StaticAssets,
  E4B_V1_STATIC,
  type E4BV1StaticAssets,
  type E4BV1StaticRole
} from './gemma4-v1-e4b-assets.mjs';
import {decodeE4BV1Bindings, type E4BV1Bindings} from './gemma4-v1-e4b-bundle.mjs';
import {createE4BV1OfflinePreparation, withE4BV1OfflineSession} from './gemma4-v1-e4b-offline.mjs';
import {e4bV1SourceIdentity, openE4BRangeSource} from './gemma4-v1-e4b-source.mjs';
import {
  createGemma4V1E4BSession,
  STRANDS_GEMMA4_V1_E4B_CONTEXT,
  type Gemma4V1E4BOwnedRunner
} from './gemma4-v1-e4b-session.mjs';
import {resolveGemma4V1ServingOptions, type Gemma4V1ServingOptions} from './gemma4-v1-session.mjs';
import {withGemma4V2Cleanup} from './gemma4-v2-cleanup.mjs';

type Source = Awaited<ReturnType<typeof openE4BRangeSource>>;
export type E4BV1RunnerFactory = (
  input: Readonly<{
    graph: ArrayBuffer;
    bindings: E4BV1Bindings;
    sources: Readonly<{base: Source; adapter: Source; head: Source}>;
    signal?: AbortSignal | null;
  }>
) => Promise<Gemma4V1E4BOwnedRunner>;
export interface E4BV1LoaderOptions extends Gemma4V1ServingOptions {
  readonly cache?: AssetCache | null;
  readonly offline?: boolean;
  readonly signal?: AbortSignal | null;
  readonly onProgress?: (progress: ModelProgress) => void;
}
type Dependencies = Readonly<{
  assets: E4BV1StaticAssets;
  createRunner: E4BV1RunnerFactory;
  createTokenizer?: (model: object, config: object) => unknown;
}>;
const sourceBase = (kind: 'base' | 'adapter' | 'head') => {
  const {repository, revision} = e4bV1SourceIdentity(kind);
  return new URL(`https://huggingface.co/${repository}/resolve/${revision}/`);
};
const invalid = (message: string) => new WebDecisionError('INVALID_ASSET', message);
function parseObject(bytes: ArrayBuffer, label: string): object {
  const value = parseJson(bytes, label);
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw invalid(`Invalid E4B ${label}.`);
  return value;
}

async function openSourceForLoad(
  kind: 'base' | 'adapter' | 'head',
  inventory: Uint8Array,
  digest: string,
  options: E4BV1LoaderOptions
) {
  const controller = new AbortController();
  const signal = options.signal;
  const abort = () => controller.abort(signal?.reason);
  signal?.addEventListener('abort', abort, {once: true});
  if (signal?.aborted) abort();
  try {
    return await waitForAbort(
      () =>
        openE4BRangeSource(inventory, digest, e4bV1SourceIdentity(kind), sourceBase(kind), {
          cache: options.cache ?? null,
          offline: options.offline ?? false,
          signal: controller.signal
        }),
      signal,
      (late) => late.dispose()
    );
  } finally {
    signal?.removeEventListener('abort', abort);
  }
}

/** Internal pinned loader; the candidate is not registered in the public catalog. */
export async function loadE4BV1Model(options: E4BV1LoaderOptions, dependencies: Dependencies) {
  if (
    !options ||
    typeof options !== 'object' ||
    (options.offline !== undefined && typeof options.offline !== 'boolean') ||
    (options.offline && !options.cache) ||
    (options.onProgress !== undefined && typeof options.onProgress !== 'function')
  )
    throw new WebDecisionError('INVALID_INPUT', 'Invalid E4B load options.');
  resolveGemma4V1ServingOptions({maxLength: STRANDS_GEMMA4_V1_E4B_CONTEXT, ...options});
  if (options.signal != null) validateH2oSignal(options.signal);
  if (!dependencies || typeof dependencies.createRunner !== 'function')
    throw invalid('E4B runner factory is required.');
  const assets = validateE4BV1StaticAssets(dependencies.assets),
    roles = Object.keys(E4B_V1_STATIC) as E4BV1StaticRole[];
  options.signal?.throwIfAborted();
  const staticBuffers = new Map<E4BV1StaticRole, ArrayBuffer>();
  const totalBytes = roles.reduce((sum, role) => sum + assets[role].metadata.bytes, 0);
  let loadedBytes = 0;
  for (const role of roles) {
    const asset = assets[role];
    const bytes = await readVerifiedAsset(asset.base, {files: {[asset.name]: asset.metadata}}, asset.name, {
      cache: options.cache,
      offline: options.offline,
      signal: options.signal,
      onBytes(count) {
        loadedBytes += count;
        options.onProgress?.({loadedBytes, totalBytes, fraction: loadedBytes / totalBytes, phase: 'model-assets'});
      }
    });
    staticBuffers.set(role, bytes);
  }
  const required = (role: E4BV1StaticRole) => {
    const bytes = staticBuffers.get(role);
    if (!bytes) throw invalid('Missing E4B artifact.');
    return bytes;
  };
  const bindings = await decodeE4BV1Bindings(required('bindings'));
  const model = parseObject(required('tokenizer'), 'tokenizer'),
    config = parseObject(required('tokenizerConfig'), 'tokenizer configuration');
  const tokenizer = (dependencies.createTokenizer ?? ((data, settings) => new Tokenizer(data, settings)))(
    model,
    config
  );
  const sourceList: Source[] = [];
  let runner: Gemma4V1E4BOwnedRunner | undefined;
  let offline: ReturnType<typeof createE4BV1OfflinePreparation> | undefined;
  try {
    for (const [kind, role] of [
      ['base', 'baseInventory'],
      ['adapter', 'adapterInventory'],
      ['head', 'headInventory']
    ] as const) {
      const source = await openSourceForLoad(kind, new Uint8Array(required(role)), E4B_V1_STATIC[role].sha256, options);
      sourceList.push(source);
    }
    const [base, adapter, head] = sourceList as [Source, Source, Source];
    if (options.cache)
      offline = createE4BV1OfflinePreparation({
        cache: options.cache,
        sources: [base, adapter, head],
        assets: roles.map((role) => assets[role]),
        offline: options.offline ?? false
      });
    runner = await waitForAbort(
      () =>
        dependencies.createRunner({
          graph: required('graph'),
          bindings,
          sources: {base, adapter, head},
          ...(options.signal === undefined ? {} : {signal: options.signal})
        }),
      options.signal,
      (late) => {
        void Promise.resolve()
          .then(() => late.dispose())
          .catch(() => {});
      }
    );
    options.signal?.throwIfAborted();
    const owned = runner;
    const managed: Gemma4V1E4BOwnedRunner = {
      supportsPrefixReuse: owned.supportsPrefixReuse,
      run: owned.run.bind(owned),
      async releaseCachedMemory() {
        try {
          await owned.releaseCachedMemory();
        } finally {
          for (const source of sourceList) source.releaseCachedMemory();
        }
      },
      dispose: () =>
        withGemma4V2Cleanup(
          () => Promise.resolve().then(() => owned.dispose()),
          () => {
            for (const source of sourceList) source.dispose();
          }
        )
    };
    const session = createGemma4V1E4BSession(tokenizer, managed, options);
    if (offline) return {modelId: 'strands-decider-e4b-gemma4-v1-2610', ...withE4BV1OfflineSession(session, offline)};
    let closed = false;
    return {
      modelId: 'strands-decider-e4b-gemma4-v1-2610',
      ...session,
      async prepareOffline() {
        if (closed) throw new WebDecisionError('SESSION_CLOSED', 'The E4B session is closed.');
        throw new WebDecisionError('ASSET_LOAD_FAILED', 'A cache is required for offline preparation.');
      },
      async isOfflineReady() {
        if (closed) throw new WebDecisionError('SESSION_CLOSED', 'The E4B session is closed.');
        return false;
      },
      dispose() {
        closed = true;
        return session.dispose();
      }
    };
  } catch (error) {
    offline?.dispose();
    if (runner) await Promise.allSettled([Promise.resolve().then(() => runner!.dispose())]);
    for (const source of sourceList) source.dispose();
    throw error;
  }
}

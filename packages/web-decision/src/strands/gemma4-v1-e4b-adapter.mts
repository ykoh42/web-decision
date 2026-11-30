import {openAssetCache} from '../assets.js';
import {validateH2oSignal} from '../h2o/signal.mjs';
import {WebDecisionError} from '../kev.js';
import {STRANDS_GEMMA4_V1_E4B_CONTEXT, STRANDS_GEMMA4_V1_E4B_MODEL} from './gemma4-v1-e4b-session.mjs';
import {resolveGemma4V1ServingOptions} from './gemma4-v1-session.mjs';
import type {E4BV1LoaderOptions} from './gemma4-v1-e4b-loader.mjs';

type Session = Readonly<{
  systemOne: (...args: never[]) => unknown;
  releaseCachedMemory: () => unknown;
  prepareOffline: (...args: never[]) => unknown;
  isOfflineReady: (...args: never[]) => unknown;
  dispose: () => void | Promise<void>;
}>;
type Options = Omit<E4BV1LoaderOptions, 'cache'> & {cache?: boolean};

/** Candidate adapter: public catalog registration is intentionally separate. */
export function createE4BV1Adapter<S extends Session>(
  loadRuntime: (options: E4BV1LoaderOptions) => Promise<S>,
  openCache = openAssetCache
) {
  return {
    async loadModel(rawOptions: object, description: {modelId: string}) {
      if (description.modelId !== STRANDS_GEMMA4_V1_E4B_MODEL)
        throw new WebDecisionError('INVALID_ASSET', 'Unexpected E4B model ID.');
      const options = rawOptions as Options;
      if (
        !options ||
        typeof options !== 'object' ||
        (options.cache !== undefined && typeof options.cache !== 'boolean') ||
        (options.offline !== undefined && typeof options.offline !== 'boolean') ||
        (options.offline && options.cache === false) ||
        (options.onProgress !== undefined && typeof options.onProgress !== 'function')
      )
        throw new WebDecisionError('INVALID_INPUT', 'Invalid E4B load options.');
      resolveGemma4V1ServingOptions({maxLength: STRANDS_GEMMA4_V1_E4B_CONTEXT, ...options});
      if (options.signal != null) validateH2oSignal(options.signal);
      const cache = await openCache(options.cache !== false, options.signal);
      const session = await loadRuntime({...options, cache});
      let disposal: Promise<void> | undefined;
      return {
        modelId: STRANDS_GEMMA4_V1_E4B_MODEL,
        description,
        systemOne: session.systemOne.bind(session) as S['systemOne'],
        releaseCachedMemory: session.releaseCachedMemory.bind(session),
        prepareOffline: session.prepareOffline.bind(session) as S['prepareOffline'],
        isOfflineReady: session.isOfflineReady.bind(session) as S['isOfflineReady'],
        dispose() {
          return (disposal ??= Promise.resolve().then(() => session.dispose()));
        }
      };
    }
  };
}

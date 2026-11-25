import manifestUrl from '../../assets/strands-gemma4-v2-e4b/gemma4-v2-e4b.json?url&no-inline';
import decoderUrl from '../../assets/strands-gemma4-v2-e4b/decoder-bindings.json?url&no-inline';
import graphUrl from '../../assets/strands-gemma4-v2-e4b/graph.wasm?url&no-inline';
import globalUrl from '../../assets/strands-gemma4-v2-e4b/rope-global.f32?url&no-inline';
import localUrl from '../../assets/strands-gemma4-v2-e4b/rope-local.f32?url&no-inline';
import scoringUrl from '../../assets/strands-gemma4-v2-e4b/scoring-e4b.bin?url&no-inline';
import inventoryUrl from '../../assets/strands-gemma4-v2-e4b/source-inventory.json?url&no-inline';
import visionUrl from '../../assets/strands-gemma4-v2-e4b/vision-bindings.json?url&no-inline';
import {WebDecisionError} from '../kev.js';
import {GEMMA4_V2_E4B_MANIFEST, loadGemma4V2E4BRuntime} from './gemma4-v2-e4b-runtime.mjs';
import type {Gemma4V2LoaderOptions} from './gemma4-v2-loader.mjs';

const emittedAssets = {
  'decoder-bindings.json': decoderUrl,
  'graph.wasm': graphUrl,
  'rope-global.f32': globalUrl,
  'rope-local.f32': localUrl,
  'scoring-e4b.bin': scoringUrl,
  'source-inventory.json': inventoryUrl,
  'vision-bindings.json': visionUrl,
  [GEMMA4_V2_E4B_MANIFEST.name]: manifestUrl
};

export function loadPackagedGemma4V2E4B(options: Gemma4V2LoaderOptions) {
  const base = new URL('.', new URL(manifestUrl, import.meta.url));
  for (const [name, path] of Object.entries(emittedAssets)) {
    if (new URL(path, import.meta.url).href !== new URL(name, base).href)
      throw new WebDecisionError('INVALID_ASSET', 'Invalid packaged Gemma E4B asset location: ' + name);
  }
  return loadGemma4V2E4BRuntime(options, {base, manifest: GEMMA4_V2_E4B_MANIFEST});
}

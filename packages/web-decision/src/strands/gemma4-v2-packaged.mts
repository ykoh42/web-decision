import graphUrl from '../../assets/strands-gemma4-v2/graph.wasm?url&no-inline';
import localUrl from '../../assets/strands-gemma4-v2/local.bin?url&no-inline';
import globalUrl from '../../assets/strands-gemma4-v2/global.bin?url&no-inline';
import scoringUrl from '../../assets/strands-gemma4-v2/scoring.bin?url&no-inline';
import manifest from '../../assets/strands-gemma4-v2/manifest.json' with {type: 'json'};
import {loadGemma4V2Runtime} from './gemma4-v2-runtime-loader.mjs';
import type {Gemma4V2LoaderOptions} from './gemma4-v2-loader.mjs';
import {gemma4V2ArtifactUrl} from './gemma4-v2-artifact.mjs';

function packagedAsset(url: string, name: keyof typeof manifest.files) {
  return gemma4V2ArtifactUrl(new URL(url, import.meta.url), name, manifest.files[name], new URL('.', import.meta.url));
}

/** Bind the E2B artifacts to their emitted addresses and original hashes. */
export function gemma4V2PackagedAssets() {
  return {
    wasm: packagedAsset(graphUrl, 'graph.wasm'),
    localFrequency: packagedAsset(localUrl, 'local.bin'),
    globalFrequency: packagedAsset(globalUrl, 'global.bin'),
    scoring: packagedAsset(scoringUrl, 'scoring.bin')
  };
}

export function loadPackagedGemma4V2(options: Gemma4V2LoaderOptions) {
  return loadGemma4V2Runtime(options, gemma4V2PackagedAssets());
}

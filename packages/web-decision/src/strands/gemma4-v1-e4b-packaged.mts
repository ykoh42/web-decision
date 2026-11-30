import graphUrl from '../../assets/strands-gemma4-v1-e4b/graph.wasm?url&no-inline';
import bindingsUrl from '../../assets/strands-gemma4-v1-e4b/decoder-bindings.json?url&no-inline';
import baseInventoryUrl from '../../assets/strands-gemma4-v1-e4b/base.inventory.json?url&no-inline';
import adapterInventoryUrl from '../../assets/strands-gemma4-v1-e4b/adapter.inventory.json?url&no-inline';
import headInventoryUrl from '../../assets/strands-gemma4-v1-e4b/head.inventory.json?url&no-inline';
import {E4B_V1_STATIC, type E4BV1StaticAssets, type E4BV1StaticRole} from './gemma4-v1-e4b-assets.mjs';
import {loadE4BV1Model, type E4BV1LoaderOptions} from './gemma4-v1-e4b-loader.mjs';
import {createE4BV1TvmRunner} from './gemma4-v1-e4b-runtime.mjs';

const tokenizerBase = new URL(
  'https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610/resolve/1344d44397c457f3be34b8ff15c593b41248c6bf/'
);

function asset(role: E4BV1StaticRole, url: URL) {
  const name = decodeURIComponent(url.pathname.slice(url.pathname.lastIndexOf('/') + 1));
  return {base: new URL('.', url), name, metadata: E4B_V1_STATIC[role]};
}

export function e4bV1PackagedAssets(): E4BV1StaticAssets {
  return {
    graph: asset('graph', new URL(graphUrl, import.meta.url)),
    bindings: asset('bindings', new URL(bindingsUrl, import.meta.url)),
    baseInventory: asset('baseInventory', new URL(baseInventoryUrl, import.meta.url)),
    adapterInventory: asset('adapterInventory', new URL(adapterInventoryUrl, import.meta.url)),
    headInventory: asset('headInventory', new URL(headInventoryUrl, import.meta.url)),
    tokenizer: asset('tokenizer', new URL('tokenizer.json', tokenizerBase)),
    tokenizerConfig: asset('tokenizerConfig', new URL('tokenizer_config.json', tokenizerBase))
  };
}

export function loadPackagedE4BV1(options: E4BV1LoaderOptions) {
  return loadE4BV1Model(options, {assets: e4bV1PackagedAssets(), createRunner: createE4BV1TvmRunner});
}

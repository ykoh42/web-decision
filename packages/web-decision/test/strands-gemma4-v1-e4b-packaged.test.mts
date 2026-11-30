import assert from 'node:assert/strict';
import * as nodeModule from 'node:module';
import test from 'node:test';
import {E4B_V1_STATIC} from '../src/strands/gemma4-v1-e4b-assets.mjs';

type Resolve = (specifier: string, context: Record<string, unknown>) => {url: string; [key: string]: unknown};
type RegisterHooks = (options: {
  resolve: (specifier: string, context: Record<string, unknown>, nextResolve: Resolve) => ReturnType<Resolve>;
}) => {deregister(): void};
const registerHooks = (nodeModule as unknown as {registerHooks?: RegisterHooks}).registerHooks;

test(
  'E4B v1 packaged assets use pinned URLs and a failed fetch prevents model loading',
  {skip: !registerHooks},
  async (t) => {
    const base = new URL('http://localhost/e4b/');
    const hooks = registerHooks!({
      resolve(specifier, context, nextResolve) {
        if (!specifier.includes('/assets/strands-gemma4-v1-e4b/') || !specifier.endsWith('?url&no-inline'))
          return nextResolve(specifier, context);
        const name = specifier.split('/').at(-1)!.split('?')[0]!;
        const code = 'export default ' + JSON.stringify(new URL('bundle-' + name, base).href);
        return {url: 'data:text/javascript,' + encodeURIComponent(code), shortCircuit: true};
      }
    });
    try {
      const {e4bV1PackagedAssets, loadPackagedE4BV1} = await import('../src/strands/gemma4-v1-e4b-packaged.mts');
      const assets = e4bV1PackagedAssets();
      for (const [role, name] of [
        ['graph', 'graph.wasm'],
        ['bindings', 'decoder-bindings.json'],
        ['baseInventory', 'base.inventory.json'],
        ['adapterInventory', 'adapter.inventory.json'],
        ['headInventory', 'head.inventory.json']
      ] as const)
        assert.deepEqual(assets[role], {base, name: 'bundle-' + name, metadata: E4B_V1_STATIC[role]});
      const checkpoint = new URL(
        'https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610/resolve/1344d44397c457f3be34b8ff15c593b41248c6bf/'
      );
      assert.deepEqual(assets.tokenizer, {base: checkpoint, name: 'tokenizer.json', metadata: E4B_V1_STATIC.tokenizer});
      assert.deepEqual(assets.tokenizerConfig, {
        base: checkpoint,
        name: 'tokenizer_config.json',
        metadata: E4B_V1_STATIC.tokenizerConfig
      });
      const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(null, {status: 404}));
      await assert.rejects(loadPackagedE4BV1({offline: true}), {code: 'INVALID_INPUT'});
      assert.equal(fetch.mock.callCount(), 0);
      await assert.rejects(loadPackagedE4BV1({}), {code: 'ASSET_LOAD_FAILED', message: /HTTP 404/u});
      assert.equal(String(fetch.mock.calls[0]!.arguments[0]), new URL('bundle-graph.wasm', base).href);
    } finally {
      hooks.deregister();
    }
  }
);

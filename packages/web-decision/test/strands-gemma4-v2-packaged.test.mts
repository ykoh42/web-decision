import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import * as nodeModule from 'node:module';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {build} from 'vite';
import manifest from '../assets/strands-gemma4-v2/manifest.json' with {type: 'json'};
import e4bManifest from '../assets/strands-gemma4-v2-e4b/manifest.json' with {type: 'json'};

type Resolve = (specifier: string, context: Record<string, unknown>) => {url: string; [key: string]: unknown};
type RegisterHooks = (options: {
  resolve: (specifier: string, context: Record<string, unknown>, nextResolve: Resolve) => ReturnType<Resolve>;
}) => {deregister(): void};
const registerHooks = (nodeModule as unknown as {registerHooks?: RegisterHooks}).registerHooks;

test('the public build emits byte-pinned E2B and E4B Gemma assets', async () => {
  const root = fileURLToPath(new URL('../', import.meta.url));
  const outDir = await mkdtemp(join(tmpdir(), 'web-decision-gemma-assets-'));
  try {
    await build({
      root,
      configFile: join(root, 'vite.config.ts'),
      logLevel: 'silent',
      build: {outDir, emptyOutDir: true}
    });
    const e2bFiles = ['graph.wasm', 'global.bin', 'local.bin', 'scoring.bin'] as const;
    const files = [
      ...e2bFiles.map((name) => [join('gemma4-v2', name), manifest.files[name]] as const),
      ...Object.entries(e4bManifest.files).map(([name, pin]) => [join('gemma4-e4b-v2', name), pin] as const)
    ];
    for (const [path, {bytes, sha256}] of files) {
      const contents = await readFile(join(outDir, path));
      assert.equal(contents.length, bytes, path);
      assert.equal(createHash('sha256').update(contents).digest('hex'), sha256, path);
    }
  } finally {
    await rm(outDir, {recursive: true, force: true});
  }
});

test(
  'the source adapter uses the packaged Gemma pins and reports unavailable assets before creating a GPU runner',
  {skip: !registerHooks},
  async (t) => {
    const base = new URL('http://localhost/gemma4-v2/');
    const hooks = registerHooks!({
      resolve(specifier, context, nextResolve) {
        if (!specifier.includes('/assets/strands-gemma4-v2/') || !specifier.endsWith('?url&no-inline'))
          return nextResolve(specifier, context);
        const name = specifier.split('/').at(-1)!.split('?')[0]!;
        const source = 'export default ' + JSON.stringify(new URL(name, base).href);
        return {url: 'data:text/javascript,' + encodeURIComponent(source), shortCircuit: true};
      }
    });
    try {
      const packaged = await import('../src/strands/gemma4-v2-packaged.mts');
      const {loadModel} = await import('../src/curated/adapters/strands-gemma4-v2.ts');
      const assets = packaged.gemma4V2PackagedAssets();
      for (const [key, name] of [
        ['wasm', 'graph.wasm'],
        ['localFrequency', 'local.bin'],
        ['globalFrequency', 'global.bin'],
        ['scoring', 'scoring.bin']
      ] as const)
        assert.deepEqual(assets[key], {base, name, metadata: manifest.files[name]});

      const scoring = new Uint8Array(
        await readFile(new URL('../assets/strands-gemma4-v2/scoring.bin', import.meta.url))
      );
      const scoringUrl = new URL('scoring.bin', base).href;
      const fetch = t.mock.method(globalThis, 'fetch', async (input: string | URL) =>
        String(input) === scoringUrl ? new Response(scoring) : new Response(null, {status: 404})
      );
      const descriptor = {modelId: manifest.modelId};
      await assert.rejects(loadModel({offline: true, cache: false}, descriptor), {code: 'INVALID_INPUT'});
      assert.equal(fetch.mock.callCount(), 0);
      await assert.rejects(loadModel({cache: false}, descriptor), {
        code: 'ASSET_LOAD_FAILED',
        message: /HTTP 404/u
      });
      const requests = fetch.mock.calls.map(({arguments: [input]}) => String(input));
      const checkpoint = `https://huggingface.co/${manifest.repository}/resolve/${manifest.revision}/`;
      assert.ok(requests.includes(new URL('config.json', checkpoint).href));
      assert.ok(requests.includes(scoringUrl));
    } finally {
      hooks.deregister();
    }
  }
);

test(
  'the public E4B model ID validates options, checks packaged assets, and uses the pinned checkpoint revision',
  {skip: !registerHooks},
  async (t) => {
    const base = new URL('http://localhost/app/assets/');
    const bundled = (name: string) => new URL('bundle-' + name, base).href;
    const hooks = registerHooks!({
      resolve(specifier, context, nextResolve) {
        if (!specifier.includes('/assets/strands-gemma4-v2-e4b/') || !specifier.endsWith('?url&no-inline'))
          return nextResolve(specifier, context);
        const name = specifier.split('/').at(-1)!.split('?')[0]!;
        const code = 'export default ' + JSON.stringify(bundled(name));
        return {url: 'data:text/javascript,' + encodeURIComponent(code), shortCircuit: true};
      }
    });
    try {
      const {loadDecisionModel} = await import('../src/curated/index.ts');
      const root = new URL('../assets/strands-gemma4-v2-e4b/', import.meta.url);
      const manifestName = 'gemma4-v2-e4b.json';
      let corrupt = true;
      const requests: string[] = [];
      t.mock.method(globalThis, 'fetch', async (input: string | URL) => {
        const url = String(input);
        requests.push(url);
        const prefix = bundled('');
        if (!url.startsWith(prefix)) return new Response(null, {status: 404});
        const name = url.slice(prefix.length);
        const bytes = new Uint8Array(await readFile(new URL(name, root)));
        if (corrupt && name === manifestName) bytes[0] = bytes[0]! ^ 1;
        return new Response(bytes);
      });
      const options = {modelId: e4bManifest.modelId, cache: false};
      await assert.rejects(loadDecisionModel({...options, maxBatch: 1}), {code: 'INVALID_INPUT'});
      await assert.rejects(loadDecisionModel({...options, maxLength: 0}), {code: 'INVALID_INPUT'});
      await assert.rejects(loadDecisionModel({...options, offline: true}), {code: 'INVALID_INPUT'});
      assert.deepEqual(requests, []);

      await assert.rejects(loadDecisionModel(options), {code: 'INVALID_ASSET'});
      assert.deepEqual(requests.splice(0), [bundled(manifestName)]);

      corrupt = false;
      await assert.rejects(loadDecisionModel({...options, maxLength: 131073}), {
        code: 'ASSET_LOAD_FAILED',
        message: /HTTP 404/u
      });
      const checkpoint = `https://huggingface.co/${e4bManifest.repository}/resolve/${e4bManifest.revision}/`;
      const source = [
        'config.json',
        'decision_config.json',
        'processor_config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'readout.safetensors'
      ];
      assert.deepEqual(
        requests.sort(),
        [
          ...[
            manifestName,
            'source-inventory.json',
            'decoder-bindings.json',
            'vision-bindings.json',
            'scoring-e4b.bin'
          ].map(bundled),
          ...source.map((name) => new URL(name, checkpoint).href)
        ].sort()
      );
    } finally {
      hooks.deregister();
    }
  }
);

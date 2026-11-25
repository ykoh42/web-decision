import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {test} from 'node:test';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {gemma4V2ParameterShapes} from '../src/strands/gemma4-v2-bindings.mjs';
import {pinnedGemma4V2OfflineAssets} from '../src/strands/gemma4-v2-offline.mjs';
import {openGemma4V2ProfileSource} from '../src/strands/gemma4-v2-source.mjs';
import {loadPinnedGemma4V2VisionBindings} from '../src/strands/gemma4-v2-vision-bindings.mjs';
import {loadGemma4V2E4BRuntime, openGemma4V2E4BPackage} from '../src/strands/gemma4-v2-e4b-runtime.mts';
import {gemma4V2E4B, gemma4V2LayerPlan} from '../src/strands/gemma4-v2-profile.mts';
import {WebDecisionError} from '../src/kev.js';

test('rejects an E4B development package bound to the cached Google base before loading weights', async (t) => {
  const manifest = JSON.stringify({
    format: 'web-decision-gemma4-e4b-v2-development-v1',
    repository: gemma4V2E4B.repository,
    revision: gemma4V2E4B.revision,
    checkpointSha256: 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503',
    checkpointVerification: {method: 'complete-sha256', bytes: checkpointBytes},
    files: {}
  });
  const base = new URL('https://assets.example.test/');
  const packagePin = {
    bytes: Buffer.byteLength(manifest),
    sha256: createHash('sha256').update(manifest).digest('hex')
  };
  t.mock.method(globalThis, 'fetch', async (url: URL) => {
    assert.equal(String(url), new URL('gemma4-v2-e4b.json', base).href);
    return new Response(manifest);
  });
  await assert.rejects(loadGemma4V2E4BRuntime({}, {base, manifest: packagePin}), (error) => {
    assert.ok(error instanceof WebDecisionError);
    assert.equal(error.code, 'INVALID_ASSET');
    assert.match(error.message, /Unexpected Gemma E4B graph manifest/u);
    return true;
  });
});

const checkpointSha256 = '125f1bb17ddcc6806b706675840d706b1fbdef9f75a001ee536ab1657e9d5cfd';
const checkpointBytes = 15992595884;
const digest = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = (value: unknown) => Buffer.from(JSON.stringify(value) + '\n');
const pin = (bytes: Uint8Array) => ({bytes: bytes.byteLength, sha256: digest(bytes)});
const pkgBase = new URL('https://assets.example.test/private-e4b/');
const sourceBase = new URL(`https://huggingface.co/${gemma4V2E4B.repository}/resolve/${gemma4V2E4B.revision}/`);

test('rejects a checkpoint hash with no full-file verification receipt', async (t) => {
  const manifest = json({
    format: 'web-decision-gemma4-e4b-v2-development-v1',
    repository: gemma4V2E4B.repository,
    revision: gemma4V2E4B.revision,
    checkpointSha256,
    files: {}
  });
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(Uint8Array.from(manifest)));
  await assert.rejects(
    loadGemma4V2E4BRuntime({}, {base: pkgBase, manifest: pin(manifest)}),
    /Unexpected Gemma E4B graph manifest/u
  );
  assert.equal(fetch.mock.callCount(), 1);
});

test('aborts package opening before bindings and rejects offline without a cache', async (t) => {
  const marker = pin(json({}));
  let fetched!: () => void;
  const started = new Promise<void>((done) => {
    fetched = done;
  });
  const fetch = t.mock.method(globalThis, 'fetch', async (_url: URL, options: RequestInit) => {
    fetched();
    await new Promise<never>((_, reject) => {
      const signal = options.signal;
      assert.ok(signal);
      signal.addEventListener('abort', () => reject(signal.reason), {once: true});
    });
    throw new Error('unreachable');
  });
  const pkg = {base: pkgBase, manifest: marker};
  await assert.rejects(loadGemma4V2E4BRuntime({offline: true}, pkg), /load options/i);
  assert.equal(fetch.mock.callCount(), 0);
  const controller = new AbortController();
  const opening = loadGemma4V2E4BRuntime({signal: controller.signal}, pkg);
  await started;
  const reason = new Error('abort package open');
  controller.abort(reason);
  await assert.rejects(opening, (error) => error === reason);
  assert.equal(fetch.mock.callCount(), 1);
});

class Cache {
  entries = new Map<string, ArrayBuffer>();
  async match(key: string) {
    const bytes = this.entries.get(key);
    return bytes === undefined ? undefined : new Response(bytes);
  }
  async put(key: string, value: Response) {
    this.entries.set(key, await value.arrayBuffer());
  }
  corrupt(hash: string) {
    const key = [...this.entries.keys()].find((entry) => entry.includes(hash));
    assert.ok(key, `cache pin ${hash}`);
    this.entries.set(key, new ArrayBuffer(2));
  }
}

async function packageFixture(root: string) {
  const lineage = {repository: gemma4V2E4B.repository, revision: gemma4V2E4B.revision};
  const tensors: Record<string, {dtype: string; length: number; shape: readonly number[]}> = {};
  const parameters = (name: string, shape: readonly number[]) => {
    const bytes = shape.reduce((n, d) => n * d, 2);
    tensors[name] = {dtype: 'BF16', length: bytes, shape};
    return {name, shape, dtype: 'BF16', bytes, packedWords: bytes / 4};
  };
  const layers = Array.from({length: 42}, (_, layer) => {
    const prefix = `model.language_model.layers.${layer}.`;
    const scalar = prefix + 'layer_scalar';
    parameters(scalar, [1]);
    return {
      layer,
      scalar,
      family: gemma4V2LayerPlan(gemma4V2E4B, layer).family,
      parameters: Object.entries(gemma4V2ParameterShapes(gemma4V2E4B, layer)).map(([name, shape]) =>
        parameters(prefix + name, shape)
      )
    };
  });
  const referenceVision = await loadPinnedGemma4V2VisionBindings();
  const visionParameter = (item: (typeof referenceVision.patch)[number]) => {
    const shape = item.name.startsWith('model.embed_vision.') ? [2560, 768] : item.shape;
    parameters(item.name, shape);
    return {...item, shape};
  };
  const visionParameters = {
    patch: referenceVision.patch.map(visionParameter),
    layers: referenceVision.layers.map((row) => ({layer: row.layer, parameters: row.parameters.map(visionParameter)})),
    projection: referenceVision.projection.map(visionParameter)
  };
  const graph = Buffer.of(0x33, 0x7a, 0x02);
  // Synthetic manifest metadata exercises the loader's claim and binding checks. The real range
  // reader below uses a separately hashed two-tensor fixture and never reads declared model bytes.
  const source = json({...lineage, bytes: checkpointBytes, sha256: checkpointSha256, tensors});
  const binding = {...lineage, sourceInventorySha256: digest(source)};
  const artifacts = {
    'graph.wasm': graph,
    'source-inventory.json': source,
    'decoder-bindings.json': json({
      ...binding,
      format: 'web-decision-gemma4-v2-decoder-bindings-v1',
      layers,
      sourceGraphArtifacts: Object.fromEntries([0, 5, 24, 29].map((family) => [family, pin(graph)]))
    }),
    'vision-bindings.json': json({
      ...binding,
      format: 'web-decision-gemma4-v2-vision-bindings-v1',
      ...visionParameters,
      sourceGraphs: {patch: pin(graph), layer: pin(graph), projection: pin(graph)}
    }),
    'rope-local.f32': Buffer.alloc(128 * 4),
    'rope-global.f32': Buffer.alloc(256 * 4),
    'scoring-e4b.bin': readFileSync(resolve(root, 'scoring-e4b.bin'))
  };
  const manifest = json({
    ...lineage,
    format: 'web-decision-gemma4-e4b-v2-development-v1',
    checkpointSha256,
    checkpointVerification: {method: 'complete-sha256', bytes: checkpointBytes},
    files: Object.fromEntries(Object.entries(artifacts).map(([name, bytes]) => [name, pin(bytes)]))
  });
  const contents = new Map(Object.entries(artifacts).map(([name, bytes]) => [new URL(name, pkgBase).href, bytes]));
  contents.set(new URL('gemma4-v2-e4b.json', pkgBase).href, manifest);
  for (const asset of Object.values(pinnedGemma4V2OfflineAssets([], gemma4V2E4B))) {
    if ('name' in asset) contents.set(new URL(asset.name, asset.base).href, readFileSync(resolve(root, asset.name)));
  }
  return {contents, pkg: {base: pkgBase, manifest: pin(manifest)}, graphHash: digest(graph)};
}

function rangeFixture() {
  const text = 'model.language_model.fixture';
  const image = 'model.vision_tower.fixture';
  const headerJson = json({
    [text]: {dtype: 'BF16', shape: [1], data_offsets: [0, 2]},
    [image]: {dtype: 'BF16', shape: [1], data_offsets: [2, 4]}
  });
  const n = 8 + headerJson.length;
  const head = Buffer.alloc(8);
  head.writeBigUInt64LE(BigInt(headerJson.length));
  const bytes = Buffer.concat([head, headerJson, Buffer.of(1, 2, 3, 4)]);
  const chunks: [number, number, string][] = [
    [0, n, digest(bytes.subarray(0, n))],
    [n, 4, digest(bytes.subarray(n))]
  ];
  const inventory = {
    format: 'web-decision-strands-gemma4-v2-source-v1',
    repository: gemma4V2E4B.repository,
    revision: gemma4V2E4B.revision,
    file: 'model.safetensors',
    bytes: bytes.length,
    sha256: digest(bytes),
    headerBytes: n,
    chunks,
    tensors: {
      [text]: {offset: n, length: 2, shape: [1], dtype: 'BF16'},
      [image]: {offset: n + 2, length: 2, shape: [1], dtype: 'BF16'}
    }
  };
  return {bytes, inventory, inventoryHash: digest(json(inventory)), weightHash: chunks[1]![2], text};
}

test('prepares E4B assets, aborts and repairs bounded ranges, then reopens with the network blocked', async (t) => {
  const root = process.env.WEB_DECISION_E4B_SMALL_ASSETS;
  if (!root) return t.skip('Opt in with verified official E4B small assets');
  const {contents, pkg, graphHash} = await packageFixture(root);
  const {bytes, inventory, inventoryHash, weightHash, text} = rangeFixture();
  const cache = new Cache();
  const weightUrl = new URL('model.safetensors', sourceBase).href;
  const graphUrl = new URL('graph.wasm', pkgBase).href;
  let block = false;
  let hold = true;
  let corruptGraph = false;
  let corruptWeight = false;
  let requestedRange!: () => void;
  const reachedRange = new Promise<void>((done) => {
    requestedRange = done;
  });
  const requests: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: URL, init?: RequestInit) => {
    assert.equal(block, false, `unexpected network: ${url}`);
    const address = String(url);
    requests.push(address);
    if (address !== weightUrl) {
      const payload = contents.get(address);
      assert.ok(payload, address);
      return new Response(Uint8Array.from(corruptGraph && address === graphUrl ? Buffer.of(0, 0, 0) : payload));
    }
    const range = /^bytes=(\d+)-(\d+)$/u.exec(new Headers(init?.headers).get('range') ?? '');
    assert.ok(range);
    const start = Number(range[1]),
      end = Number(range[2]);
    if (start && hold) {
      requestedRange();
      const signal = init?.signal;
      assert.ok(signal);
      await new Promise((_, reject) => {
        if (signal.aborted) reject(signal.reason);
        else signal.addEventListener('abort', () => reject(signal.reason), {once: true});
      });
    }
    const chunk = Uint8Array.from(bytes.subarray(start, end + 1));
    if (start && corruptWeight) chunk[0] = chunk[0]! ^ 1;
    return new Response(chunk, {status: 206, headers: {'content-range': `bytes ${start}-${end}/${bytes.length}`}});
  });
  let disposed = 0;
  let imageReady = false;
  const seams: NonNullable<Parameters<typeof openGemma4V2E4BPackage>[2]> = {
    openSource: (options) => openGemma4V2ProfileSource(inventory, inventoryHash, gemma4V2E4B, options),
    imagePreparer: {
      async prepareOffline() {
        imageReady = true;
      },
      async isOfflineReady() {
        return imageReady;
      },
      async prepareImage() {
        throw new Error('no images in this inference fixture');
      }
    },
    createRunner: async ({source, readout}) => {
      assert.equal(source.profile, gemma4V2E4B);
      assert.equal(readout.length, 255 * 2560 * 2);
      return {
        async run() {
          assert.deepEqual(Array.from(await source.readTensor(text)), [1, 2]);
          return [0, 1];
        },
        releaseCachedMemory() {
          source.releaseCachedMemory();
        },
        dispose() {
          disposed++;
        }
      };
    }
  };
  const model = await openGemma4V2E4BPackage({cache}, pkg, seams);
  assert.equal(await model.isOfflineReady(), false);
  const controller = new AbortController();
  const prepare = model.prepareOffline({signal: controller.signal});
  await reachedRange;
  const reason = new Error('abort pending E4B byte range');
  controller.abort(reason);
  await assert.rejects(prepare, (error) => error === reason);
  assert.equal(await model.isOfflineReady(), false);
  hold = false;
  corruptWeight = true;
  await assert.rejects(model.prepareOffline(), /digest|integrity|hash/u);
  assert.equal(await model.isOfflineReady(), false);
  corruptWeight = false;
  await model.prepareOffline();
  assert.equal(await model.isOfflineReady(), true);
  assert.ok(requests.includes(graphUrl));
  cache.corrupt(graphHash);
  assert.equal(await model.isOfflineReady(), false);
  corruptGraph = true;
  await assert.rejects(model.prepareOffline());
  assert.equal(await model.isOfflineReady(), false);
  corruptGraph = false;
  await model.prepareOffline();
  cache.corrupt(weightHash);
  block = true;
  const damaged = await openGemma4V2E4BPackage({cache, offline: true}, pkg, seams);
  try {
    await assert.rejects(damaged.prepareOffline(), /Verified weights are not available offline/u);
  } finally {
    await damaged.dispose();
  }
  block = false;
  const beforeRepair = requests.length;
  await model.prepareOffline();
  assert.deepEqual(requests.slice(beforeRepair), [weightUrl]);
  await model.dispose();
  block = true;
  const reopened = await openGemma4V2E4BPackage({cache, offline: true}, pkg, seams);
  try {
    assert.equal(await reopened.isOfflineReady(), true);
    await reopened.prepareOffline();
    await reopened.systemOne({state: 'State', questions: {ready: {type: 'noul', instructions: 'Ready?'}}});
  } finally {
    await reopened.dispose();
  }
  assert.equal(disposed, 3);
  await assert.rejects(reopened.prepareOffline(), /closed/i);
});

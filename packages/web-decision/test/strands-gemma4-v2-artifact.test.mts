import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {gemma4V2ArtifactUrl, readGemma4V2Artifact} from '../src/strands/gemma4-v2-artifact.mjs';

const body = Buffer.from([0, 31, 255]);
const metadata = {bytes: body.length, sha256: createHash('sha256').update(body).digest('hex')};
const base = new URL('https://app.example/assets/');

test('uses a bundler-renamed path with unchanged artifact metadata', async (t) => {
  const fetch = t.mock.method(globalThis, 'fetch', async (value: string) => {
    assert.equal(String(value), 'https://app.example/assets/graph-1a2b.wasm');
    return new Response(Uint8Array.from(body));
  });
  const asset = gemma4V2ArtifactUrl(new URL('graph-1a2b.wasm', base), 'graph.wasm', metadata, base);
  assert.deepEqual(asset, {base, name: 'graph-1a2b.wasm', metadata});
  assert.deepEqual(Buffer.from(await readGemma4V2Artifact(asset)), body);
  assert.equal(fetch.mock.callCount(), 1);
});

test('validates embedded artifacts offline without ever calling fetch', async (t) => {
  const fetch = t.mock.method(globalThis, 'fetch', () => assert.fail('Inline artifacts do not use fetch'));
  const embedded = (data: Buffer) =>
    gemma4V2ArtifactUrl(
      new URL('data:application/octet-stream;base64,' + data.toString('base64')),
      'local.bin',
      metadata,
      base
    );
  const status: boolean[] = [];
  assert.deepEqual(
    Buffer.from(
      await readGemma4V2Artifact(embedded(body), {
        offline: true,
        onCacheStatus: (cached) => status.push(cached)
      })
    ),
    body
  );
  assert.deepEqual(status, [true]);
  await assert.rejects(readGemma4V2Artifact(embedded(Buffer.from([1, 31, 255])), {offline: true}), {
    code: 'INVALID_ASSET'
  });
  await assert.rejects(readGemma4V2Artifact(embedded(Buffer.alloc(4)), {offline: true}), {code: 'INVALID_ASSET'});
  await assert.rejects(
    readGemma4V2Artifact(embedded(body), {signal: AbortSignal.abort(new Error('stopped'))}),
    /stopped/u
  );
  assert.equal(fetch.mock.callCount(), 0);
});

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {test} from 'node:test';
import {loadGemma4V2E4BRuntime} from '../src/strands/gemma4-v2-e4b-runtime.mts';
import {gemma4V2E4B} from '../src/strands/gemma4-v2-profile.mts';
import {WebDecisionError} from '../src/kev.js';

test('rejects an E4B development package bound to the cached Google base before loading weights', async (t) => {
  const manifest = JSON.stringify({
    format: 'web-decision-gemma4-e4b-v2-development-v1',
    repository: gemma4V2E4B.repository,
    revision: gemma4V2E4B.revision,
    checkpointSha256: 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503',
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

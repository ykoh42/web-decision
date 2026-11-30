import assert from 'node:assert/strict';
import {test} from 'node:test';
import {forbiddenOfflineRequest} from './gemma-v1-e4b-offline-traffic.mjs';

test('permits the local app shell but detects remote and model-asset requests', () => {
  const origin = 'http://127.0.0.1:41773';
  assert.equal(forbiddenOfflineRequest(origin + '/__gemma_public_archive/dist/index.js', origin), undefined);
  assert.equal(forbiddenOfflineRequest(origin + '/__gemma_public_archive/tokenizers.mjs', origin), undefined);
  assert.equal(forbiddenOfflineRequest('data:text/plain,example', origin), undefined);
  assert.equal(
    forbiddenOfflineRequest(origin + '/__gemma_public_archive/dist/gemma4-v1-e4b/graph.wasm', origin),
    origin + '/__gemma_public_archive/dist/gemma4-v1-e4b/graph.wasm'
  );
  assert.equal(
    forbiddenOfflineRequest('https://huggingface.co/a/model?token=not-recorded', origin),
    'https://huggingface.co/a/model'
  );
});

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {remoteCheckpointTarget, verifyRemoteObservation} from './gemma-v1-e4b-remote-evidence.mjs';

const digest = 'a'.repeat(64);
const target = remoteCheckpointTarget('base', {
  repository: 'org/model',
  revision: 'abcdef',
  file: 'model.bin',
  bytes: 9,
  sha256: digest,
  chunks: [
    [0, 5, digest],
    [5, 4, digest]
  ]
});
const observed = {
  role: 'base',
  requestedUrl: target.url,
  finalHost: 'cdn.example',
  status: 206,
  bytes: 5,
  sha256: digest,
  contentRange: 'bytes 0-4/9',
  contentLength: '5'
};

test('binds actual 206 bytes and browser-readable range headers to a pinned chunk', () => {
  assert.deepEqual(verifyRemoteObservation(target, observed), observed);
  for (const bad of [
    {...observed, status: 200},
    {...observed, sha256: 'b'.repeat(64)},
    {...observed, bytes: 4},
    {...observed, contentRange: null},
    {...observed, contentLength: null},
    {...observed, finalHost: '127.0.0.1'},
    {...observed, requestedUrl: 'https://example.invalid/'}
  ])
    assert.throws(() => verifyRemoteObservation(target, bad));
});

test('does not infer full-checkpoint coverage from one range', () => {
  assert.equal(target.bytes, 5);
  assert.equal(target.range?.total, 9);
  assert.throws(() =>
    remoteCheckpointTarget('base', {
      repository: 'org/model',
      revision: 'abcdef',
      file: 'model.bin',
      bytes: 9,
      sha256: digest,
      chunks: [[1, 5, digest]]
    })
  );
});

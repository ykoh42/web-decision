import assert from 'node:assert/strict';
import {createHash, webcrypto} from 'node:crypto';
import {test} from 'node:test';
import {runInNewContext} from 'node:vm';
import {fetchE4BBounded} from './gemma-v1-e4b-bounded-fetch.mjs';
import type {RemoteTarget} from './gemma-v1-e4b-remote-evidence.mjs';

const bytes = new Uint8Array([1, 2, 3, 4]);
const target: RemoteTarget = {
  role: 'base',
  url: 'https://huggingface.co/org/model/resolve/rev/model.bin',
  bytes: bytes.length,
  sha256: createHash('sha256').update(bytes).digest('hex'),
  range: {offset: 0, total: 16}
};

function fakeResponse(status: number, headers: Record<string, string>, chunks: Uint8Array[]) {
  let reads = 0,
    cancels = 0;
  const reader = {
    async read() {
      const chunk = chunks[reads++];
      return chunk ? {done: false, value: chunk} : {done: true};
    },
    async cancel() {
      cancels++;
    },
    releaseLock() {}
  };
  const response = {
    status,
    headers: new Headers(headers),
    url: 'https://cdn.example/file',
    body: {
      getReader() {
        return reader;
      },
      async cancel() {
        cancels++;
      }
    }
  } as unknown as Response;
  return {response, stats: () => ({reads, cancels})};
}

async function withResponse(response: Response, action: () => Promise<void>) {
  const previousFetch = globalThis.fetch;
  const previousCrypto = globalThis.crypto;
  globalThis.fetch = (async () => response) as typeof fetch;
  Object.defineProperty(globalThis, 'crypto', {value: webcrypto, configurable: true});
  try {
    await action();
  } finally {
    globalThis.fetch = previousFetch;
    Object.defineProperty(globalThis, 'crypto', {value: previousCrypto, configurable: true});
  }
}

test('reads and hashes a valid response only up to its pinned length', async () => {
  const fake = fakeResponse(206, {'content-range': 'bytes 0-3/16', 'content-length': '4'}, [
    bytes.subarray(0, 2),
    bytes.subarray(2)
  ]);
  await withResponse(fake.response, async () => {
    const result = await fetchE4BBounded(target);
    assert.equal(result.sha256, target.sha256);
    assert.equal(result.bytes, 4);
  });
});

test('the serialized browser function has no external closure dependencies', async () => {
  const fake = fakeResponse(206, {'content-range': 'bytes 0-3/16', 'content-length': '4'}, [bytes]);
  const serialized = runInNewContext(`(${fetchE4BBounded.toString()})`, {
    fetch: async () => fake.response,
    crypto: webcrypto,
    Uint8Array,
    Number,
    Error,
    URL
  }) as typeof fetchE4BBounded;
  const result = await serialized(target);
  assert.equal(result.sha256, target.sha256);
  assert.equal(result.bytes, 4);
});

test('cancels an ignored range before reading a possible whole checkpoint', async () => {
  const fake = fakeResponse(200, {'content-length': '16000000000'}, [bytes]);
  await withResponse(fake.response, async () => assert.rejects(fetchE4BBounded(target), /Unexpected HTTP 200/));
  assert.deepEqual(fake.stats(), {reads: 0, cancels: 1});
});

test('rejects bad headers, an oversized stream, and a truncated stream', async () => {
  const badHeaders = fakeResponse(206, {'content-range': 'bytes 0-15/16', 'content-length': '16'}, [bytes]);
  await withResponse(badHeaders.response, async () => assert.rejects(fetchE4BBounded(target), /range headers/));
  assert.deepEqual(badHeaders.stats(), {reads: 0, cancels: 1});
  const excess = fakeResponse(206, {'content-range': 'bytes 0-3/16', 'content-length': '4'}, [bytes, bytes]);
  await withResponse(excess.response, async () => assert.rejects(fetchE4BBounded(target), /exceeded/));
  assert.equal(excess.stats().cancels, 1);
  const short = fakeResponse(206, {'content-range': 'bytes 0-3/16', 'content-length': '4'}, [bytes.subarray(0, 2)]);
  await withResponse(short.response, async () => assert.rejects(fetchE4BBounded(target), /ended before/));
  assert.equal(short.stats().cancels, 1);
});

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {record} from './curated-gpu-evidence.mts';
import {checkpointUrl, inventorySha256, requiredOfflineWeightBytes} from './strands-gemma4-v2-local-checkpoint.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';

type Chunk = readonly [number, number, string];
type Inventory = {bytes: number; sha256: string; chunks: readonly Chunk[]};
type StaticPin = {url: string; name: string; bytes: number; sha256: string};
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function host(value: unknown) {
  assert.ok(typeof value === 'string');
  assert.ok(value === 'huggingface.co' || value.endsWith('.huggingface.co') || value.endsWith('.hf.co'));
}

/** Verify receipt fields only; callers must bind original bytes and reviewed producer closure. */
export function assertA640Transport(input: {
  long: Record<string, unknown>;
  corpus: Record<string, unknown>;
  online: Record<string, unknown>;
  localBytes: Buffer;
  inventory: Inventory;
  requiredDigests: readonly string[];
  staticPins: readonly StaticPin[];
  longProcessSha256: string;
  expectedOfflineRehash: unknown;
}) {
  const {
    long,
    corpus,
    online,
    localBytes,
    inventory,
    requiredDigests,
    staticPins,
    longProcessSha256,
    expectedOfflineRehash
  } = input;
  const local = record(JSON.parse(localBytes.toString('utf8')), 'Invalid local range ledger');
  assert.deepEqual(online.archive, a640LongIdentity.archive);
  assert.equal(online.sourceCommit, a640LongIdentity.sourceCommit);
  assert.equal(online.releaseApproved, false);
  assert.equal(online.observation, 'model-load-range');
  assert.equal(online.wholeCheckpointOnlineDownloadVerified, false);
  assert.equal(online.sourceUrl, checkpointUrl);
  const first = record(online.firstObservedRange, 'Missing actual model-load range');
  const [offset, length, hash] = inventory.chunks[0]!;
  assert.deepEqual([offset, length], [0, 4_194_304]);
  assert.equal(first.url, checkpointUrl);
  host(first.host);
  assert.deepEqual(
    [first.observation, first.status, first.requestRange, first.contentRange, first.bytes, first.sha256],
    [
      'model-load-range',
      206,
      `bytes=${offset}-${offset + length - 1}`,
      `bytes ${offset}-${offset + length - 1}/${inventory.bytes}`,
      length,
      hash
    ]
  );
  assert.deepEqual(long.firstObservedRange, first);
  assert.deepEqual(long.onlineStatic, online.onlineStatic);
  assert.ok(Array.isArray(online.onlineStatic));
  assert.equal(online.onlineStatic.length, staticPins.length);
  for (const [index, pin] of staticPins.entries()) {
    const entry = record(online.onlineStatic[index], 'Missing live static response');
    assert.deepEqual(
      [entry.name, entry.url, entry.bytes, entry.sha256, entry.status],
      [pin.name, pin.url, pin.bytes, pin.sha256, 200]
    );
    host(entry.host);
  }
  assert.deepEqual(
    [local.mode, local.wholeCheckpointOnlineDownloadVerified, local.fileSha256, local.fileBytes, local.inventorySha256],
    ['verified-local-checkpoint-http-range', false, inventory.sha256, inventory.bytes, inventorySha256]
  );
  assert.ok(Array.isArray(local.ranges));
  const byRange = new Map(
    inventory.chunks.map(([start, size, digest]) => [
      `bytes=${start}-${start + size - 1}`,
      {status: 206, contentRange: `bytes ${start}-${start + size - 1}/${inventory.bytes}`, bytes: size, sha256: digest}
    ])
  );
  const seen = new Set<string>();
  const required = new Set(requiredDigests);
  let localRequiredBytes = 0;
  for (const item of local.ranges) {
    const value = record(item, 'Invalid local range');
    assert.ok(typeof value.requestRange === 'string' && value.requestRange !== first.requestRange);
    assert.ok(!seen.has(value.requestRange));
    seen.add(value.requestRange);
    const expected = byRange.get(value.requestRange);
    assert.ok(expected, 'Unpinned local range');
    for (const [key, expectedValue] of Object.entries(expected)) assert.equal(value[key], expectedValue);
    assert.ok(typeof value.count === 'number' && Number.isSafeInteger(value.count) && value.count > 0);
    if (required.has(expected.sha256)) localRequiredBytes += expected.bytes;
  }
  const observed = new Set([hash, ...local.ranges.map((item) => String(record(item, 'Invalid local range').sha256))]);
  for (const digest of required) assert.ok(observed.has(digest), 'Missing required verified range');
  assert.deepEqual(
    [local.requiredRanges, local.requiredBytes, local.localRequiredBytes],
    [requiredDigests.length, requiredOfflineWeightBytes, localRequiredBytes]
  );
  assert.equal(localRequiredBytes + length, requiredOfflineWeightBytes);
  const {ranges, ...summary} = local;
  void ranges;
  const expectedSummary = {...summary, distinctServedRanges: local.ranges.length, ledgerSha256: sha(localBytes)};
  assert.deepEqual(long.localTransport, expectedSummary);
  const checkpoint = record(corpus.checkpointTransport, 'Missing corpus transport');
  assert.deepEqual(checkpoint, {
    mode: 'verified-local-checkpoint-with-separate-pinned-public-range',
    sourceUrl: checkpointUrl,
    firstObservedRange: first,
    onlineStatic: online.onlineStatic,
    localTransport: expectedSummary,
    wholeCheckpointOnlineDownloadVerified: false,
    observation: 'preceding-exact-owned-32k',
    longReceipt: longProcessSha256
  });
  assert.deepEqual(long.profileIdentity, corpus.profileIdentity);
  assert.deepEqual(online.profileIdentity, long.profileIdentity);
  const profile = record(long.profileIdentity, 'Missing private profile identity');
  assert.ok(typeof profile.dev === 'number' && Number.isSafeInteger(profile.dev) && profile.dev > 0);
  assert.ok(typeof profile.ino === 'number' && Number.isSafeInteger(profile.ino) && profile.ino > 0);
  assert.deepEqual(long.browserCDP, corpus.browserCDP);
  assert.deepEqual(long.host, corpus.host);
  assert.deepEqual(long.adapter, corpus.adapter);
  const cdp = record(long.browserCDP, 'Missing Chromium version evidence');
  assert.ok(cdp.product === 'Chrome/158.0.8127.18' || cdp.product === 'HeadlessChrome/158.0.8127.18');
  assert.equal(cdp.protocolVersion, '1.3');
  assert.equal(cdp.revision, '@6449d9f9a6a906edff724b7b220199b3fde4615c');
  const browser = record(long.browser, 'Missing Chromium browser evidence');
  assert.deepEqual([browser.name, browser.version], ['chromium', '158.0.8127.18']);
  assert.deepEqual(corpus.browser, browser);
  const device = record(record(long.host, 'Missing host evidence').device, 'Missing physical host');
  assert.equal(device.isVirtual, false);
  assert.ok(typeof device.model === 'string' && device.model.trim());
  for (const stage of [long, corpus]) {
    assert.deepEqual(stage.cacheVerification, {verifiedBytes: 9_693_795_461, verifiedEntries: 9191});
    const storage = record(stage.storage, 'Missing persistent storage evidence');
    assert.equal(storage.mode, 'persistent-chromium-profile');
    assert.equal(storage.origin, 'http://127.0.0.1:44387');
    assert.equal(storage.requiredOfflineWeightBytes, requiredOfflineWeightBytes);
    const quota = record(storage.before, 'Missing Chromium quota');
    assert.ok(typeof quota.quota === 'number' && Number.isSafeInteger(quota.quota) && quota.quota >= 9_750_000_000);
    assert.ok(
      typeof quota.usage === 'number' &&
        Number.isSafeInteger(quota.usage) &&
        quota.usage >= 0 &&
        quota.usage <= quota.quota
    );
    assert.equal(quota.overrideActive, false);
  }
  const initial = record(record(long.storage, 'Missing storage').before, 'Missing initial quota');
  assert.equal(initial.usage, 0);
  assert.ok((initial.quota as number) - (initial.usage as number) >= 9_750_000_000);
  assert.deepEqual(record(long.storage, 'Missing storage').prepared, {
    readyBefore: false,
    readyAfter: true,
    upstreamBytes: requiredOfflineWeightBytes
  });
  assert.deepEqual(record(corpus.storage, 'Missing storage').prepared, {
    readyBefore: true,
    readyAfter: true,
    upstreamBytes: 0
  });
  assert.equal(record(long.rehash, 'Missing initial preparation').mode, 'online-prepareOffline-after-short-inference');
  assert.deepEqual(corpus.rehash, expectedOfflineRehash);
  const offline = record(corpus.offline, 'Missing offline inference');
  assert.equal(offline.browserRestarted, true);
  assert.equal(offline.cacheStatus, 'complete');
  assert.deepEqual(offline.blockedRequests, []);
}

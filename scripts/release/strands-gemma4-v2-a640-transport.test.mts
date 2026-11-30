import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {assertA640Transport} from './strands-gemma4-v2-a640-transport.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';
import {checkpointUrl, inventorySha256, requiredOfflineWeightBytes} from './strands-gemma4-v2-local-checkpoint.mts';

const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
function synthetic() {
  const chunks: Array<readonly [number, number, string]> = [];
  for (let offset = 0; offset < requiredOfflineWeightBytes;) {
    const size = Math.min(4_194_304, requiredOfflineWeightBytes - offset);
    chunks.push([offset, size, sha(String(offset))]);
    offset += size;
  }
  const inventory = {bytes: 10_246_621_918, sha256: 'a'.repeat(64), chunks};
  const ranges = chunks.slice(1).map(([start, bytes, digest]) => ({
    requestRange: `bytes=${start}-${start + bytes - 1}`,
    contentRange: `bytes ${start}-${start + bytes - 1}/${inventory.bytes}`,
    status: 206,
    bytes,
    sha256: digest,
    count: 1
  }));
  const first = {
    url: checkpointUrl,
    host: 'huggingface.co',
    requestRange: 'bytes=0-4194303',
    contentRange: `bytes 0-4194303/${inventory.bytes}`,
    status: 206,
    bytes: 4_194_304,
    sha256: chunks[0]![2],
    observation: 'model-load-range'
  };
  const staticPins = Array.from({length: 6}, (_, index) => ({
    name: `asset-${index}`,
    url: `https://huggingface.co/asset-${index}`,
    bytes: 1,
    sha256: sha(String(index))
  }));
  const onlineStatic = staticPins.map((pin) => ({...pin, host: 'huggingface.co', status: 200}));
  const local = {
    mode: 'verified-local-checkpoint-http-range',
    wholeCheckpointOnlineDownloadVerified: false,
    fileSha256: inventory.sha256,
    fileBytes: inventory.bytes,
    inventorySha256,
    ranges,
    requiredRanges: chunks.length,
    requiredBytes: requiredOfflineWeightBytes,
    localRequiredBytes: requiredOfflineWeightBytes - first.bytes
  };
  const localBytes = Buffer.from(JSON.stringify(local));
  const {ranges: _ranges, ...summary} = local;
  const localTransport = {...summary, distinctServedRanges: ranges.length, ledgerSha256: sha(localBytes)};
  const profileIdentity = {dev: 1, ino: 2};
  const cacheVerification = {verifiedBytes: 9_693_795_461, verifiedEntries: 9191};
  const storage = {
    mode: 'persistent-chromium-profile',
    origin: 'http://127.0.0.1:44387',
    requiredOfflineWeightBytes,
    before: {quota: requiredOfflineWeightBytes * 2, usage: 0, overrideActive: false},
    prepared: {readyBefore: false, readyAfter: true, upstreamBytes: requiredOfflineWeightBytes}
  };
  const corpusStorage = {...storage, prepared: {readyBefore: true, readyAfter: true, upstreamBytes: 0}};
  const expectedOfflineRehash = {mode: 'synthetic-offline-rehash'};
  const online = {
    archive: a640LongIdentity.archive,
    sourceCommit: a640LongIdentity.sourceCommit,
    releaseApproved: false,
    observation: 'model-load-range',
    wholeCheckpointOnlineDownloadVerified: false,
    sourceUrl: checkpointUrl,
    firstObservedRange: first,
    onlineStatic,
    profileIdentity
  };
  const long = {
    firstObservedRange: first,
    onlineStatic,
    localTransport,
    profileIdentity,
    cacheVerification,
    storage,
    rehash: {mode: 'online-prepareOffline-after-short-inference'},
    browser: {name: 'chromium', version: '158.0.8127.18'},
    browserCDP: {
      product: 'Chrome/158.0.8127.18',
      protocolVersion: '1.3',
      revision: '@6449d9f9a6a906edff724b7b220199b3fde4615c'
    },
    host: {device: {model: 'synthetic', isVirtual: false}},
    adapter: {isFallbackAdapter: false}
  };
  const longProcessSha256 = sha('synthetic process');
  const corpus = {
    profileIdentity,
    browser: long.browser,
    browserCDP: long.browserCDP,
    host: long.host,
    adapter: long.adapter,
    cacheVerification,
    storage: corpusStorage,
    rehash: expectedOfflineRehash,
    offline: {browserRestarted: true, cacheStatus: 'complete', blockedRequests: []},
    checkpointTransport: {
      mode: 'verified-local-checkpoint-with-separate-pinned-public-range',
      sourceUrl: checkpointUrl,
      firstObservedRange: first,
      onlineStatic,
      localTransport,
      wholeCheckpointOnlineDownloadVerified: false,
      observation: 'preceding-exact-owned-32k',
      longReceipt: longProcessSha256
    }
  };
  return {
    long,
    corpus,
    online,
    localBytes,
    inventory,
    requiredDigests: chunks.map((chunk) => chunk[2]),
    staticPins,
    longProcessSha256,
    expectedOfflineRehash
  };
}

test('synthetic transport separates real-model online proof and verified local ranges', () => {
  const x = synthetic();
  assert.doesNotThrow(() => assertA640Transport(x));
  assert.throws(() => assertA640Transport({...x, online: {...x.online, observation: 'independent-probe'}}));
  assert.throws(() =>
    assertA640Transport({
      ...x,
      online: {...x.online, firstObservedRange: {...x.online.firstObservedRange, sha256: 'f'.repeat(64)}}
    })
  );
  assert.throws(() => assertA640Transport({...x, corpus: {...x.corpus, profileIdentity: {dev: 1, ino: 3}}}));
  assert.throws(() =>
    assertA640Transport({...x, long: {...x.long, host: undefined}, corpus: {...x.corpus, host: undefined}})
  );
  assert.throws(() =>
    assertA640Transport({...x, long: {...x.long, browserCDP: undefined}, corpus: {...x.corpus, browserCDP: undefined}})
  );
  const wrongBrowser = {...x.long.browserCDP, revision: '@wrong'};
  assert.throws(() =>
    assertA640Transport({
      ...x,
      long: {...x.long, browserCDP: wrongBrowser},
      corpus: {...x.corpus, browserCDP: wrongBrowser}
    })
  );
  const virtualHost = {device: {model: 'synthetic', isVirtual: true}};
  assert.throws(() =>
    assertA640Transport({...x, long: {...x.long, host: virtualHost}, corpus: {...x.corpus, host: virtualHost}})
  );
  const overridden = {...x.long.storage, before: {...x.long.storage.before, overrideActive: true}};
  assert.throws(() => assertA640Transport({...x, long: {...x.long, storage: overridden}}));
  const insufficient = {...x.long.storage, before: {...x.long.storage.before, quota: 9_650_000_000}};
  assert.throws(() => assertA640Transport({...x, long: {...x.long, storage: insufficient}}));
  const dirty = {...x.long.storage, before: {...x.long.storage.before, usage: 1}};
  assert.throws(() => assertA640Transport({...x, long: {...x.long, storage: dirty}}));
  assert.throws(() => assertA640Transport({...x, corpus: {...x.corpus, cacheVerification: {verifiedEntries: 1}}}));
  assert.throws(() => assertA640Transport({...x, longProcessSha256: 'f'.repeat(64)}));
  const local = JSON.parse(x.localBytes.toString());
  local.ranges.pop();
  assert.throws(() => assertA640Transport({...x, localBytes: Buffer.from(JSON.stringify(local))}));
  local.ranges.push(local.ranges[0]);
  assert.throws(() => assertA640Transport({...x, localBytes: Buffer.from(JSON.stringify(local))}));
});

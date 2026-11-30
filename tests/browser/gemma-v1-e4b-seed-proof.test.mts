import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {readE4BV1Inventory} from './gemma-v1-e4b-local-checkpoints.mjs';
import {assertE4BLocalSeedCoverage, type SourceInventory} from './gemma-v1-e4b-seed-proof.mjs';

const digest = 'a'.repeat(64);
const inventory: SourceInventory = {
  repository: 'test/model',
  revision: 'rev',
  file: 'model.bin',
  bytes: 5,
  sha256: digest,
  chunks: [
    [0, 3, digest],
    [3, 2, digest]
  ]
};
const url = 'https://huggingface.co/test/model/resolve/rev/model.bin';
const seed = {
  mode: 'verified-local-checkpoints-http-range',
  wholeCheckpointOnlineDownloadVerified: false,
  sources: {
    [url]: {
      sha256: digest,
      ranges: [
        {requestRange: 'bytes=0-2', contentRange: 'bytes 0-2/5', status: 206, bytes: 3, sha256: digest, count: 1},
        {requestRange: 'bytes=3-4', contentRange: 'bytes 3-4/5', status: 206, bytes: 2, sha256: digest, count: 2}
      ]
    }
  }
};

test('requires verified local delivery of every pinned range', () => {
  assert.deepEqual(assertE4BLocalSeedCoverage(seed, [inventory]), [{url, ranges: 2, bytes: 5}]);
  const missing = structuredClone(seed);
  missing.sources[url]!.ranges.pop();
  assert.throws(() => assertE4BLocalSeedCoverage(missing, [inventory]));
  const duplicate = structuredClone(seed);
  duplicate.sources[url]!.ranges[1] = duplicate.sources[url]!.ranges[0]!;
  assert.throws(() => assertE4BLocalSeedCoverage(duplicate, [inventory]));
  const wrong = structuredClone(seed);
  wrong.sources[url]!.ranges[0]!.sha256 = 'wrong';
  assert.throws(() => assertE4BLocalSeedCoverage(wrong, [inventory]));
});

test('does not mistake local seed or incomplete inventory for remote coverage', () => {
  assert.throws(() => assertE4BLocalSeedCoverage({...seed, wholeCheckpointOnlineDownloadVerified: true}, [inventory]));
  assert.throws(() => assertE4BLocalSeedCoverage(seed, [{...inventory, bytes: 6}]));
  assert.throws(() => assertE4BLocalSeedCoverage(seed, [{...inventory, chunks: [[1, 4, digest]]}]));
});

test('checks every range of the three actual pinned inventories', async () => {
  const inventories = await Promise.all(
    (['base', 'adapter', 'head'] as const).map(async (role) =>
      readE4BV1Inventory(
        role,
        await readFile(
          new URL(`../../packages/web-decision/assets/strands-gemma4-v1-e4b/${role}.inventory.json`, import.meta.url)
        )
      )
    )
  );
  const sources = Object.fromEntries(
    inventories.map((item) => {
      const sourceUrl = `https://huggingface.co/${item.repository}/resolve/${item.revision}/${item.file}`;
      return [
        sourceUrl,
        {
          sha256: item.sha256,
          ranges: item.chunks.map(([offset, length, sha256]) => ({
            requestRange: `bytes=${offset}-${offset + length - 1}`,
            contentRange: `bytes ${offset}-${offset + length - 1}/${item.bytes}`,
            status: 206,
            bytes: length,
            sha256,
            count: 1
          }))
        }
      ];
    })
  );
  const coverage = assertE4BLocalSeedCoverage(
    {mode: 'verified-local-checkpoints-http-range', wholeCheckpointOnlineDownloadVerified: false, sources},
    inventories
  );
  assert.deepEqual(
    coverage.map((item) => item.ranges),
    [10_342, 100, 4]
  );
  assert.equal(
    coverage.reduce((sum, item) => sum + item.bytes, 0),
    16_426_996_404
  );
});

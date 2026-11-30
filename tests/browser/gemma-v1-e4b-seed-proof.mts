import assert from 'node:assert/strict';

type Range = readonly [offset: number, length: number, sha256: string];
export type SourceInventory = Readonly<{
  repository: string;
  revision: string;
  file: string;
  bytes: number;
  sha256: string;
  chunks: readonly Range[];
}>;
type ServedRange = Readonly<{
  requestRange: string;
  contentRange: string;
  status: number;
  bytes: number;
  sha256: string;
  count: number;
}>;
type LocalSeed = Readonly<{
  mode: string;
  wholeCheckpointOnlineDownloadVerified: boolean;
  sources: Record<string, {sha256: string; ranges: readonly ServedRange[]}>;
}>;

function expectedRanges(inventory: SourceInventory) {
  const expected = new Map<string, Range>();
  let end = 0;
  for (const chunk of inventory.chunks) {
    const [offset, length, digest] = chunk;
    assert.equal(offset, end, 'Checkpoint inventory is not contiguous.');
    assert.ok(Number.isSafeInteger(length) && length > 0 && /^[a-f0-9]{64}$/u.test(digest));
    const key = `bytes=${offset}-${offset + length - 1}`;
    assert.equal(expected.has(key), false, 'Duplicate checkpoint range.');
    expected.set(key, chunk);
    end += length;
  }
  assert.equal(end, inventory.bytes, 'Checkpoint inventory is incomplete.');
  return expected;
}

function checkSource(inventory: SourceInventory, source: LocalSeed['sources'][string]) {
  assert.ok(source && Array.isArray(source.ranges));
  assert.equal(source.sha256, inventory.sha256, 'Seed checkpoint digest differs.');
  const expected = expectedRanges(inventory);
  assert.equal(source.ranges.length, expected.size, 'Seed did not serve every checkpoint range.');
  for (const actual of source.ranges) {
    const chunk = expected.get(actual.requestRange);
    assert.ok(chunk, 'Unexpected or duplicate seed checkpoint range.');
    const [offset, length, digest] = chunk;
    assert.equal(actual.contentRange, `bytes ${offset}-${offset + length - 1}/${inventory.bytes}`);
    assert.equal(actual.status, 206);
    assert.equal(actual.bytes, length);
    assert.equal(actual.sha256, digest);
    assert.ok(Number.isSafeInteger(actual.count) && actual.count > 0);
    expected.delete(actual.requestRange);
  }
  assert.equal(expected.size, 0, 'Missing seed checkpoint range.');
  return {ranges: source.ranges.length, bytes: inventory.bytes};
}

/** The local route must have served every pinned byte; it is not a remote transfer. */
export function assertE4BLocalSeedCoverage(value: unknown, inventories: readonly SourceInventory[]) {
  assert.ok(value && typeof value === 'object');
  const local = value as LocalSeed;
  assert.equal(local.mode, 'verified-local-checkpoints-http-range');
  assert.equal(local.wholeCheckpointOnlineDownloadVerified, false);
  assert.ok(local.sources && typeof local.sources === 'object');
  assert.equal(Object.keys(local.sources).length, inventories.length);
  return inventories.map((inventory) => {
    const url = `https://huggingface.co/${inventory.repository}/resolve/${inventory.revision}/${inventory.file}`;
    return {url, ...checkSource(inventory, local.sources[url]!)};
  });
}

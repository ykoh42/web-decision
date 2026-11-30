import assert from 'node:assert/strict';
import {test} from 'node:test';
import {e4bDiskReserveBytes, e4bWeightBytes, resourceFailure} from './gemma-v1-e4b-persistent-resources.mjs';

test('requires real available disk and memory at the boundary', () => {
  const minimum = e4bWeightBytes + e4bDiskReserveBytes;
  assert.equal(resourceFailure({diskFreeBytes: minimum, memoryFreePercent: 25}, e4bWeightBytes), undefined);
  assert.match(resourceFailure({diskFreeBytes: minimum - 1, memoryFreePercent: 25}, e4bWeightBytes)!, /disk/);
  assert.match(resourceFailure({diskFreeBytes: minimum, memoryFreePercent: 24}, e4bWeightBytes)!, /memory/);
  assert.equal(resourceFailure({diskFreeBytes: e4bDiskReserveBytes, memoryFreePercent: 25}, 0), undefined);
});

test('rejects invalid measurements instead of treating them as available', () => {
  for (const value of [NaN, Infinity, -1, 101])
    assert.match(
      resourceFailure({diskFreeBytes: e4bWeightBytes + e4bDiskReserveBytes, memoryFreePercent: value}, 0)!,
      /memory/
    );
  assert.match(resourceFailure({diskFreeBytes: NaN, memoryFreePercent: 50}, 0)!, /filesystem/);
  assert.match(resourceFailure({diskFreeBytes: e4bWeightBytes, memoryFreePercent: 50}, -1)!, /filesystem/);
});

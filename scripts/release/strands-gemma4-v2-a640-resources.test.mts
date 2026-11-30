import assert from 'node:assert/strict';
import test from 'node:test';
import {verifyA640Resources} from './strands-gemma4-v2-a640-resources.mts';

const time = (seconds: number) => new Date(Date.UTC(2026, 0, 1, 0, 0, seconds)).toISOString();
const completed = {startedAt: time(0), checkedAt: time(8), exit: {startedAt: time(2), closedAt: time(6)}};
const admission = 14 * 1024 ** 3 + 9_750_000_000;
const samples = [
  {at: time(0), diskFreeBytes: admission, memoryFreePercent: 25, admission: true},
  {at: time(1), diskFreeBytes: admission, memoryFreePercent: 25, admission: true},
  {at: time(7), diskFreeBytes: 14 * 1024 ** 3, memoryFreePercent: 25, admission: false}
];
const bytes = (value: unknown[]) => Buffer.from(value.map((x) => JSON.stringify(x)).join('\n') + '\n');
test('synthetic resource timeline rejects floor, admission, timestamp and cadence violations', () => {
  assert.doesNotThrow(() => verifyA640Resources(bytes(samples), completed));
  for (const mutation of [
    {...samples[2], memoryFreePercent: 24},
    {...samples[2], memoryFreePercent: '25'},
    {...samples[2], diskFreeBytes: 14 * 1024 ** 3 - 1},
    {...samples[2], at: time(5)},
    {...samples[2], at: 2026},
    {...samples[2], admission: true}
  ])
    assert.throws(() => verifyA640Resources(bytes([samples[0], samples[1], mutation]), completed));
  assert.throws(() => verifyA640Resources(bytes([samples[0], samples[2]]), completed));
  assert.throws(() => verifyA640Resources(bytes(samples), {...completed, checkedAt: time(70)}));
});

import assert from 'node:assert/strict';
import {record} from './curated-gpu-evidence.mts';

const floor = 14 * 1024 ** 3;
const cacheBudget = 9_750_000_000;
function timestamp(value: unknown): number {
  assert.ok(typeof value === 'string' && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$/.test(value));
  const time = Date.parse(value);
  assert.ok(Number.isFinite(time) && new Date(time).toISOString() === value);
  return time;
}

/** Recheck the original disk/memory floors and resource cadence, never modifying them. */
export function verifyA640Resources(bytes: Buffer, completed: Record<string, unknown>) {
  const text = bytes.toString('utf8');
  assert.ok(text.endsWith('\n'));
  const samples = text
    .trimEnd()
    .split('\n')
    .map((line) => record(JSON.parse(line), 'Invalid resource sample'));
  const exit = record(completed.exit, 'Missing child interval');
  const begin = timestamp(completed.startedAt);
  const launch = timestamp(exit.startedAt);
  const close = timestamp(exit.closedAt);
  const end = timestamp(completed.checkedAt);
  assert.ok(begin <= launch && launch <= close && close <= end);
  assert.ok(samples.length >= 2);
  const admitted = samples.filter((sample) => sample.admission === true);
  assert.equal(admitted.length, 2);
  assert.equal(samples[0]!.admission, true);
  assert.equal(samples.at(-1)!.admission, false);
  const lastAdmission = timestamp(admitted[1]!.at);
  assert.ok(launch >= lastAdmission && launch - lastAdmission <= 10_000);
  let previous = begin;
  for (const sample of samples) {
    assert.equal(typeof sample.admission, 'boolean');
    assert.ok(typeof sample.memoryFreePercent === 'number' && Number.isSafeInteger(sample.memoryFreePercent));
    assert.ok(sample.memoryFreePercent >= 25 && sample.memoryFreePercent <= 100);
    assert.ok(typeof sample.diskFreeBytes === 'number' && Number.isSafeInteger(sample.diskFreeBytes));
    assert.ok(sample.diskFreeBytes >= floor + (sample.admission ? cacheBudget : 0));
    const at = timestamp(sample.at);
    assert.ok(at >= previous && at <= end && at - previous <= 60_000);
    previous = at;
  }
  assert.ok(previous >= close && end - previous <= 60_000);
}

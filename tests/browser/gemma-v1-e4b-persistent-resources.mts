import {execFileSync} from 'node:child_process';
import {statfs} from 'node:fs/promises';

export const e4bDiskReserveBytes = 6 * 1024 ** 3;
export const e4bWeightBytes = 16_426_996_404;
export type Resources = Readonly<{diskFreeBytes: number; memoryFreePercent: number}>;

/** Use operating-system availability only; StorageManager estimates are not enforcement limits. */
export function resourceFailure(resources: Resources, remainingBytes: number): string | undefined {
  const {diskFreeBytes, memoryFreePercent} = resources;
  if (
    !Number.isSafeInteger(diskFreeBytes) ||
    diskFreeBytes < 0 ||
    !Number.isSafeInteger(remainingBytes) ||
    remainingBytes < 0
  )
    return 'Invalid filesystem resource measurement.';
  if (!Number.isFinite(memoryFreePercent) || memoryFreePercent < 0 || memoryFreePercent > 100)
    return 'Invalid system memory measurement.';
  if (diskFreeBytes < remainingBytes + e4bDiskReserveBytes) return 'Insufficient actual free disk space and reserve.';
  if (memoryFreePercent < 25) return 'System memory availability fell below 25%.';
  return undefined;
}

export async function readE4BResources(path: string): Promise<Resources> {
  const fs = await statfs(path);
  const output = execFileSync('memory_pressure', ['-Q'], {encoding: 'utf8'});
  const match = /System-wide memory free percentage:\s*(\d+)%/u.exec(output);
  if (!match) throw new Error('System memory availability is unavailable.');
  return {diskFreeBytes: fs.bavail * fs.bsize, memoryFreePercent: Number(match[1])};
}

export function watchE4BResources(path: string, close: () => Promise<void>) {
  let failure: string | undefined;
  let checking = false;
  const timer = setInterval(() => {
    if (checking || failure) return;
    checking = true;
    void readE4BResources(path)
      .then((value) => {
        failure = resourceFailure(value, 0);
      })
      .catch((error: unknown) => {
        failure = `Resource monitoring failed: ${String(error)}`;
      })
      .finally(() => {
        checking = false;
        if (failure) void close().catch(() => {});
      });
  }, 10_000);
  return {
    assertHealthy() {
      if (failure) throw new Error(failure);
    },
    stop() {
      clearInterval(timer);
    }
  };
}

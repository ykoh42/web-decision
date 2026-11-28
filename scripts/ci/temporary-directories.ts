import {mkdtempSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

/** Create a temporary directory for a synchronous task and remove it afterward. */
export function withTemporaryDirectory<Result>(prefix: string, callback: (directory: string) => Result): Result {
  const directory = mkdtempSync(join(tmpdir(), prefix));
  try {
    return callback(directory);
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}

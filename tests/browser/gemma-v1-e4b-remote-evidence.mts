import assert from 'node:assert/strict';
import type {SourceInventory} from './gemma-v1-e4b-seed-proof.mjs';

export type RemoteTarget = Readonly<{
  role: string;
  url: string;
  bytes: number;
  sha256: string;
  range?: Readonly<{offset: number; total: number}>;
}>;
export type RemoteObservation = Readonly<{
  role: string;
  requestedUrl: string;
  finalHost: string;
  status: number;
  bytes: number;
  sha256: string;
  contentRange: string | null;
  contentLength: string | null;
}>;

/** Only the first pinned chunk is fetched for each checkpoint. */
export function remoteCheckpointTarget(role: string, inventory: SourceInventory): RemoteTarget {
  const [offset, bytes, digest] = inventory.chunks[0] ?? [];
  assert.equal(offset, 0, 'First pinned chunk must start at zero.');
  assert.ok(Number.isSafeInteger(bytes) && bytes! > 0 && /^[a-f0-9]{64}$/u.test(digest ?? ''));
  return {
    role,
    url: `https://huggingface.co/${inventory.repository}/resolve/${inventory.revision}/${inventory.file}`,
    bytes: bytes!,
    sha256: digest!,
    range: {offset: 0, total: inventory.bytes}
  };
}

export function verifyRemoteObservation(target: RemoteTarget, actual: RemoteObservation) {
  assert.equal(actual.role, target.role);
  assert.equal(actual.requestedUrl, target.url);
  assert.ok(actual.finalHost && actual.finalHost !== '127.0.0.1' && actual.finalHost !== 'localhost');
  assert.equal(actual.bytes, target.bytes, 'Remote body length differs.');
  assert.equal(actual.sha256, target.sha256, 'Remote body digest differs.');
  if (target.range) {
    assert.equal(actual.status, 206);
    assert.equal(
      actual.contentRange,
      `bytes ${target.range.offset}-${target.range.offset + target.bytes - 1}/${target.range.total}`
    );
    assert.equal(actual.contentLength, String(target.bytes));
  } else assert.equal(actual.status, 200);
  return actual;
}

import assert from 'node:assert/strict';
import {record} from './curated-gpu-evidence.mts';
import {
  gemmaV2ArchiveTokenizerSha256,
  verifyGemmaArchiveResources
} from '../../tests/browser/gemma-v2-exact-archive-page.mts';
import type {ArchiveInfo} from './verify-release-evidence.ts';

/** Corpus's own offline bootstrap, distinct from the preceding cold asset responses. */
export function assertA640BootstrapShape(value: unknown, scorerPath: string) {
  const bootstrap = record(value, 'Missing corpus offline bootstrap');
  assert.deepEqual(Object.keys(bootstrap).sort(), ['served', 'tokenizerServed', 'tokenizerSha256']);
  assert.equal(bootstrap.tokenizerServed, true);
  assert.equal(bootstrap.tokenizerSha256, gemmaV2ArchiveTokenizerSha256);
  const served = record(bootstrap.served, 'Missing offline bootstrap responses');
  for (const path of ['dist/index.js', scorerPath]) assert.ok(Object.hasOwn(served, path));
  for (const [path, hash] of Object.entries(served)) {
    assert.ok(path.startsWith('dist/') && path.endsWith('.js'), 'Offline bootstrap served a non-JavaScript asset');
    assert.ok(typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash));
  }
  return served;
}

export async function verifyA640OfflineBootstrap(value: unknown, archive: ArchiveInfo, scorerPath: string) {
  const served = assertA640BootstrapShape(value, scorerPath);
  await verifyGemmaArchiveResources(archive.installedRoot, archive.archiveFiles, served, ['dist/index.js', scorerPath]);
}

import assert from 'node:assert/strict';
import {mkdtemp, realpath, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {verifyA640PersistentEvidence} from './strands-gemma4-v2-a640-persistent-evidence.mts';

test('unreviewed producer and absent raw evidence fail before any input is accepted', async () => {
  const tmp = await realpath(await mkdtemp(join(tmpdir(), 'a640-unreviewed-producer-')));
  try {
    const manifest = join(tmp, 'PINS.json');
    await writeFile(manifest, JSON.stringify({'/synthetic/path': 'a'.repeat(64)}));
    await assert.rejects(
      verifyA640PersistentEvidence({
        source: '/missing',
        archive: '/missing',
        installed: '/missing',
        golden: '/missing',
        nativeEvidence: '/missing',
        producerManifest: manifest,
        longDirectory: '/missing',
        corpusDirectory: '/missing',
        checkpoint: '/missing'
      }),
      /No reviewed a640 persistent producer closure/
    );
  } finally {
    await rm(tmp, {recursive: true, force: true});
  }
});

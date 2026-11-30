import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtemp, realpath, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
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

test('public a640 CLI accepts normalized report paths and rejects unreviewed producer without an import cycle', async () => {
  const tmp = await realpath(await mkdtemp(join(tmpdir(), 'a640-public-cli-')));
  try {
    const manifest = join(tmp, 'PINS.json');
    await writeFile(manifest, JSON.stringify({'/synthetic/path': 'a'.repeat(64)}));
    const run = (report: string) =>
      spawnSync(
        process.execPath,
        [
          '--import',
          import.meta.resolve('tsx'),
          fileURLToPath(new URL('./strands-gemma4-v2-release-evidence.mts', import.meta.url)),
          '/missing/archive',
          '/missing/installed',
          report,
          '/missing/native',
          '/missing/golden',
          '--split-a640',
          '/missing/long'
        ],
        {
          encoding: 'utf8',
          env: {
            ...process.env,
            WEB_DECISION_SPLIT_TESTED_ROOT: '/missing/source',
            WEB_DECISION_SPLIT_PRODUCER_MANIFEST: manifest,
            WEB_DECISION_SPLIT_LOCAL_CHECKPOINT: '/missing/checkpoint'
          }
        }
      );
    for (const report of ['./corpus/playwright.json', 'corpus/./playwright.json', '/corpus/playwright.json']) {
      const result = run(report);
      assert.equal(result.status, 1);
      assert.equal(result.stdout, '');
      assert.match(result.stderr, /No reviewed a640 persistent producer closure is pinned/);
      assert.doesNotMatch(result.stderr, /unsettled top-level await/i);
    }
    const invalid = run('./corpus/not-playwright.json');
    assert.equal(invalid.status, 1);
    assert.equal(invalid.stdout, '');
    assert.match(invalid.stderr, /Expected the original corpus Playwright report/);
  } finally {
    await rm(tmp, {recursive: true, force: true});
  }
});

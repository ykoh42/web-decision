import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync, mkdirSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {assertE4BV1SourceLink} from './strands-gemma4-v1-e4b-source-link.mjs';

test('links only the reviewed verifier changes to the tested source', () => {
  const root = mkdtempSync(join(tmpdir(), 'e4b-link-test-'));
  const git = (...args: string[]) => execFileSync('git', args, {cwd: root, stdio: 'pipe'}).toString().trim();
  const commit = () => {
    git('add', '.');
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'test');
    return git('rev-parse', 'HEAD');
  };
  const packageText =
    '{"scripts": {"test:quality:release": "node scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts next"}}\n';
  try {
    git('init', '-q');
    writeFileSync(join(root, 'package.json'), packageText);
    writeFileSync(join(root, 'pnpm-lock.yaml'), 'lock\n');
    mkdirSync(join(root, 'packages/web-decision/src'), {recursive: true});
    writeFileSync(join(root, 'packages/web-decision/src/model.ts'), 'model\n');
    const tested = commit();
    mkdirSync(join(root, 'tests/browser'), {recursive: true});
    writeFileSync(join(root, 'tests/browser/gemma-v1-e4b-case-plan.mts'), 'verifier\n');
    writeFileSync(
      join(root, 'package.json'),
      packageText.replace(' next', ' scripts/release/strands-gemma4-v1-e4b-candidate.test.mts next')
    );
    const verifier = commit();
    assert.equal(assertE4BV1SourceLink(root, tested, verifier).verificationFiles.length, 2);
    assert.throws(() => assertE4BV1SourceLink(root, verifier, tested));
    writeFileSync(join(root, 'pnpm-lock.yaml'), 'changed\n');
    assert.throws(
      () => assertE4BV1SourceLink(root, tested, commit()),
      /Non-verification source changed: pnpm-lock.yaml/u
    );
    git('reset', '--hard', '-q', verifier);
    writeFileSync(join(root, 'packages/web-decision/src/model.ts'), 'changed\n');
    assert.throws(() => assertE4BV1SourceLink(root, tested, commit()), /Non-verification source changed/u);
    git('reset', '--hard', '-q', verifier);
    writeFileSync(join(root, 'package.json'), packageText.replace(' next', ' other next'));
    assert.throws(() => assertE4BV1SourceLink(root, tested, commit()), /Unexpected root package.json change/u);
  } finally {
    rmSync(root, {recursive: true, force: true});
  }
});

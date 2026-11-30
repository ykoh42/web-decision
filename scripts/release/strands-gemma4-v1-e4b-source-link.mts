import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {gitEnvironmentFor} from '../git-worktree-environment.mjs';
import {cleanSourceCommit} from './curated-gpu-evidence.mjs';

// Restrict the split to these already-reviewed verifier-only files.
const verificationFiles = new Set([
  'packages/web-decision/test/strands-gemma4-v1-curated.test.mts',
  'packages/web-decision/test/strands-gemma4-v1-e4b-packaged.test.mts',
  'packages/web-decision/test/strands-gemma4-v1-e4b-runtime.test.mts',
  'scripts/release/strands-gemma4-v1-e4b-candidate.mts',
  'scripts/release/strands-gemma4-v1-e4b-candidate.test.mts',
  'scripts/release/strands-gemma4-v1-e4b-source-link.mts',
  'scripts/release/strands-gemma4-v1-e4b-source-link.test.mts',
  'scripts/release/tsconfig.json',
  'scripts/strands/gemma4_v1_e4b/e4b_batch_protocol_reference.py',
  'scripts/strands/gemma4_v1_e4b/e4b_compare_reference.py',
  'scripts/strands/gemma4_v1_e4b/test_e4b_compare_reference.py',
  'tests/browser/gemma-v1-e4b-bounded-fetch.mts',
  'tests/browser/gemma-v1-e4b-bounded-fetch.test.mts',
  'tests/browser/gemma-v1-e4b-case-plan.mts',
  'tests/browser/gemma-v1-e4b-case-plan.test.mts',
  'tests/browser/gemma-v1-e4b-case-record.mts',
  'tests/browser/gemma-v1-e4b-case-record.test.mts',
  'tests/browser/gemma-v1-e4b-persistent-cases.spec.ts',
  'tests/browser/gemma-v1-e4b-persistent-offline.spec.ts',
  'tests/browser/gemma-v1-e4b-persistent-support.mts',
  'tests/browser/tsconfig.curated.json'
]);
const addedTest = 'scripts/release/strands-gemma4-v1-e4b-candidate.test.mts';
const precedingTest = 'scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts';

function assertPackageChange(before: string, after: string) {
  const command = JSON.parse(before).scripts?.['test:quality:release'];
  assert.equal(typeof command, 'string');
  const oldPart = `${precedingTest} `;
  assert.equal(command.split(oldPart).length, 2);
  const oldEntry = `"test:quality:release": ${JSON.stringify(command)}`;
  const newEntry = `"test:quality:release": ${JSON.stringify(command.replace(oldPart, `${oldPart}${addedTest} `))}`;
  assert.equal(before.split(oldEntry).length, 2);
  assert.equal(after, before.replace(oldEntry, newEntry), 'Unexpected root package.json change.');
}

export function assertE4BV1SourceLink(root: string, testedCommit: string, verifierCommit: string) {
  assert.match(testedCommit, /^[a-f0-9]{40}$/u);
  assert.match(verifierCommit, /^[a-f0-9]{40}$/u);
  const options = {cwd: root, env: gitEnvironmentFor(root)};
  const git = (...args: string[]) =>
    execFileSync('git', ['--no-optional-locks', '--no-replace-objects', ...args], options);
  git('merge-base', '--is-ancestor', testedCommit, verifierCommit);
  const changes = git('diff', '--no-renames', '--name-only', '-z', testedCommit, verifierCommit)
    .toString('utf8')
    .split('\0')
    .filter(Boolean);
  for (const file of changes)
    assert.ok(file === 'package.json' || verificationFiles.has(file), `Non-verification source changed: ${file}`);
  if (changes.includes('package.json'))
    assertPackageChange(
      git('show', `${testedCommit}:package.json`).toString(),
      git('show', `${verifierCommit}:package.json`).toString()
    );
  return {testedCommit, verifierCommit, verificationFiles: changes};
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [root, testedCommit] = process.argv.slice(2);
  assert.ok(root && testedCommit, 'Provide clean verifier checkout and tested source commit.');
  const verifierCommit = cleanSourceCommit(resolve(root));
  console.log(JSON.stringify(assertE4BV1SourceLink(resolve(root), testedCommit, verifierCommit), null, 2));
}

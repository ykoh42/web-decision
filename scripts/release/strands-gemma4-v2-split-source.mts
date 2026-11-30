import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {gitEnvironmentFor} from '../git-worktree-environment.mjs';

const releaseTest = 'test:quality:release';
const existingTest = ' scripts/release/strands-gemma4-v2-release-evidence.test.mts ';
// These are the only root package arguments a verification-only commit may add.
const splitTests =
  'scripts/release/strands-gemma4-v2-split-evidence.test.mts ' +
  'scripts/release/strands-gemma4-v2-split-source.test.mts ';
const pythonWorkflows = ['.github/workflows/python-quality.yml', '.github/workflows/release-checks.yml'];
const invalidPythonPin = 'actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97b';
const correctedPythonPin = 'actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97';
const kananaEvidence =
  'scripts/release/evidence/kanana-current/bfa9922b25a32e37d09783b67ad26b4c9284432095c5feb307d243857c0c768a.json';
const kananaEvidenceSha256 = 'c5716ae8ab34c7d06401f26ebe3df5241e9af6cd5f158dd2302d92a9adf345d0';

// Only release verification code and its tests may differ from the tested package source.
const allowed = new Set([
  'scripts/release/strands-gemma4-v2-a640-long-policy.mts',
  'scripts/release/strands-gemma4-v2-a640-bootstrap.mts',
  'scripts/release/strands-gemma4-v2-a640-bootstrap.test.mts',
  'scripts/release/strands-gemma4-v2-a640-stage-binding.mts',
  'scripts/release/strands-gemma4-v2-a640-stage-binding.test.mts',
  'scripts/release/strands-gemma4-v2-a640-long-record.mts',
  'scripts/release/strands-gemma4-v2-a640-long-record.test.mts',
  'scripts/release/strands-gemma4-v2-a640-reference.test.mts',
  'scripts/release/strands-gemma4-v2-a640-e2e.test.mts',
  'scripts/release/strands-gemma4-v2-a640-transport.mts',
  'scripts/release/strands-gemma4-v2-a640-transport.test.mts',
  'scripts/release/strands-gemma4-v2-a640-resources.mts',
  'scripts/release/strands-gemma4-v2-a640-resources.test.mts',
  'scripts/release/strands-gemma4-v2-a640-persistent-evidence.mts',
  'scripts/release/strands-gemma4-v2-a640-persistent-evidence.test.mts',
  'scripts/release/strands-gemma4-v2-release-evidence.mts',
  'scripts/release/strands-gemma4-v2-release-evidence.test.mts',
  'scripts/release/RELEASE-EVIDENCE.md',
  'scripts/release/strands-gemma4-v2-vite-replay.mts',
  'scripts/release/strands-gemma4-v2-local-checkpoint.mts',
  'scripts/release/strands-gemma4-v2-persistent-variant.mts',
  'scripts/release/strands-gemma4-v2-persistent-trace.mts',
  'scripts/release/strands-gemma4-v2-warm-seed.mts',
  'scripts/release/strands-gemma4-v2-split-candidate.mts',
  'scripts/release/strands-gemma4-v2-split-evidence.mts',
  'scripts/release/strands-gemma4-v2-split-evidence.test.mts',
  'scripts/release/strands-gemma4-v2-split-producer.mts',
  'scripts/release/strands-gemma4-v2-split-source.mts',
  'scripts/release/strands-gemma4-v2-split-source.test.mts',
  'scripts/release/mapika-current-evidence.mts',
  'scripts/release/mapika-release-evidence.mts',
  'scripts/release/mapika-release-evidence.test.mts'
]);

// These already-reviewed release-only changes must remain byte-identical to
// the named a640 formal tree; they are not an allowance for package changes.
const a640FormalCommit = 'a68bc080bc6123ef446ab36713f6fef55e002804';
const a640SourceCommit = '54ac61a8e011418ac34dc77d5fc16e84452a69d3';
const a640GuideCommit = '8c076f38b72b102b2994b7ea07bca0b29779dc32';
const a640GuideHashes = new Map([
  ['.github/RELEASING.md', '2eb5005cb3e03d30c702839091a4fdaec2e0764b59839d2afac1b12d81b2eba2'],
  ['scripts/release/RELEASE-EVIDENCE.md', '96c96a6c3359ab9caf4c315e7b76eb677e6bf0878f39b15578e01923a3b64fbd']
]);

export function assertA640Guide(path: string, before: Buffer, after: Buffer) {
  const expected = a640GuideHashes.get(path);
  assert.ok(expected, `Unexpected a640 guide: ${path}`);
  assert.ok(
    before.equals(after) || createHash('sha256').update(after).digest('hex') === expected,
    `Unexpected a640 guide change: ${path}`
  );
}

export function assertA640Guides(show: (commit: string, path: string) => Buffer, verifierCommit: string) {
  for (const [path, baseline] of [
    ['.github/RELEASING.md', a640FormalCommit],
    ['scripts/release/RELEASE-EVIDENCE.md', a640GuideCommit]
  ] as const)
    assertA640Guide(path, show(baseline, path), show(verifierCommit, path));
}
const a640AddedConfig = new Map([
  ['.github/workflows/a640-e2bv2-evidence.yml', '78bd80182dd47dcf935504ec69d1bb8099454b6c740ad3aaf5df88eace6c822a'],
  ['scripts/release/tsconfig.a640-evidence.json', 'f5abacde646f803c14523d3b4a9a081f6da09a688707e17b6a36dbe4f60d2c2c']
]);
const a640FormalFiles = new Set([
  '.github/RELEASING.md',
  'scripts/release/evidence/gemma4-v2-e4b/a6406d5ff6808dd5a0a4b0191d590b79c93d65697535c48f8e9507f9abdde559.json',
  'scripts/release/strands-gemma4-v2-e4b-browser.mts',
  'scripts/release/strands-gemma4-v2-e4b-policy.mts',
  'scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts'
]);

function assertSplitReleaseTestCommand(before: string, after: string) {
  const original = JSON.parse(before).scripts?.[releaseTest];
  assert.ok(typeof original === 'string' && original.split(existingTest).length === 2);
  const entry = JSON.stringify(releaseTest) + ': ' + JSON.stringify(original);
  assert.equal(before.split(entry).length, 2);
  const updated =
    JSON.stringify(releaseTest) + ': ' + JSON.stringify(original.replace(existingTest, existingTest + splitTests));
  assert.equal(
    after,
    before.replace(entry, updated),
    'Only the two split release tests may be added to root package.json.'
  );
}

export function assertSplitVerifierSource(root: string, testedCommit: string, verifierCommit: string) {
  assert.match(testedCommit, /^[a-f0-9]{40}$/u);
  assert.match(verifierCommit, /^[a-f0-9]{40}$/u);
  const options = {cwd: root, env: gitEnvironmentFor(root)};
  execFileSync(
    'git',
    ['--no-optional-locks', '--no-replace-objects', 'merge-base', '--is-ancestor', testedCommit, verifierCommit],
    options
  );
  const changes = execFileSync(
    'git',
    [
      '--no-optional-locks',
      '--no-replace-objects',
      'diff',
      '--no-renames',
      '--name-only',
      '-z',
      testedCommit,
      verifierCommit
    ],
    options
  )
    .toString('utf8')
    .split('\0')
    .filter(Boolean);
  for (const path of changes)
    assert.ok(
      path === 'package.json' ||
        path === kananaEvidence ||
        allowed.has(path) ||
        a640AddedConfig.has(path) ||
        a640FormalFiles.has(path) ||
        pythonWorkflows.includes(path),
      `Tested source differs outside release verification: ${path}`
    );
  for (const path of changes.filter(
    (name) => a640FormalFiles.has(name) && !(testedCommit === a640SourceCommit && name === '.github/RELEASING.md')
  )) {
    const show = (commit: string) =>
      execFileSync('git', ['--no-optional-locks', '--no-replace-objects', 'show', `${commit}:${path}`], options);
    assert.deepEqual(show(verifierCommit), show(a640FormalCommit), `Formal release-only file differs: ${path}`);
  }
  if (testedCommit === a640SourceCommit)
    assertA640Guides(
      (commit, path) =>
        execFileSync('git', ['--no-optional-locks', '--no-replace-objects', 'show', `${commit}:${path}`], options),
      verifierCommit
    );
  for (const path of changes.filter((name) => a640AddedConfig.has(name))) {
    const bytes = execFileSync(
      'git',
      ['--no-optional-locks', '--no-replace-objects', 'show', `${verifierCommit}:${path}`],
      options
    );
    assert.equal(
      createHash('sha256').update(bytes).digest('hex'),
      a640AddedConfig.get(path),
      `a640 CI config differs: ${path}`
    );
  }
  if (changes.includes(kananaEvidence)) {
    const bytes = execFileSync(
      'git',
      ['--no-optional-locks', '--no-replace-objects', 'show', `${verifierCommit}:${kananaEvidence}`],
      options
    );
    assert.equal(
      createHash('sha256').update(bytes).digest('hex'),
      kananaEvidenceSha256,
      'Unexpected Kanana evidence bytes.'
    );
  }
  const changedWorkflows = pythonWorkflows.filter((path) => changes.includes(path));
  if (changedWorkflows.length) {
    assert.deepEqual(changedWorkflows, pythonWorkflows, 'Both Python workflow pins must be corrected together.');
    for (const path of changedWorkflows) {
      const show = (commit: string) =>
        execFileSync(
          'git',
          ['--no-optional-locks', '--no-replace-objects', 'show', `${commit}:${path}`],
          options
        ).toString('utf8');
      const before = show(testedCommit);
      const after = show(verifierCommit);
      assert.equal(before.split(invalidPythonPin).length, 2, `Unexpected original Python pin: ${path}`);
      assert.equal(
        after,
        before.replace(invalidPythonPin, correctedPythonPin),
        `Unexpected Python workflow change: ${path}`
      );
    }
  }
  if (changes.includes('package.json')) {
    const read = (commit: string) =>
      execFileSync(
        'git',
        ['--no-optional-locks', '--no-replace-objects', 'show', commit + ':package.json'],
        options
      ).toString('utf8');
    assertSplitReleaseTestCommand(read(testedCommit), read(verifierCommit));
  }
  return {testedCommit, verifierCommit, verificationFiles: changes};
}

import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gitEnvironmentFor} from '../git-worktree-environment.mjs';
import {record, sha256} from './curated-gpu-evidence.mjs';
import {assertE4bBrowserProof, verifyE4bBrowser} from './strands-gemma4-v2-e4b-browser.mjs';
import {verifyE4bNative} from './strands-gemma4-v2-e4b-native.mjs';
import {
  e4bCohort,
  e4bEvidencePath,
  e4bPin,
  rawVerifierPins,
  reviewedReceiptPins
} from './strands-gemma4-v2-e4b-policy.mjs';

function assertDigest(value: unknown) {
  assert.match(typeof value === 'string' ? value : '', /^[a-f0-9]{64}$/u);
}

type NativeInput = Parameters<typeof verifyE4bNative>[0];
type BrowserInput = Omit<Parameters<typeof verifyE4bBrowser>[0], 'source' | 'archive' | 'installed'>;

export async function inspectExactE4b(input: NativeInput & {browser?: BrowserInput}) {
  const native = await verifyE4bNative(input);
  const subject = {modelId: e4bPin.modelId, sourceCommit: e4bPin.sourceCommit, archive: e4bPin.archive};
  if (!input.browser)
    return {status: 'native-verified-browser-evidence-pending', releaseApproved: false, ...subject, native};
  const browser = await verifyE4bBrowser({
    verifier: input.browser.verifier,
    evidence: input.browser.evidence,
    golden: input.browser.golden,
    archive: input.archive,
    installed: input.installed,
    source: input.source
  });
  assert.deepEqual(
    await verifyE4bNative(input),
    native,
    'Native build and package inputs changed during verification.'
  );
  return {status: 'reviewable-exact-e4b-model-evidence', releaseApproved: false, ...subject, native, browser};
}

export function assertE4bReceipt(value: unknown) {
  const summary = record(value, 'No exact E4B evidence receipt.');
  assert.equal(summary.status, 'reviewable-exact-e4b-model-evidence');
  assert.equal(summary.releaseApproved, false);
  assert.equal(summary.modelId, e4bPin.modelId);
  assert.equal(summary.sourceCommit, e4bPin.sourceCommit);
  assert.deepEqual(summary.archive, e4bPin.archive);
  assert.deepEqual(summary.native, e4bPin.native, 'The original independent native receipts differ.');
  const browser = record(summary.browser, 'Complete raw WebGPU evidence is required.');
  assert.ok(
    typeof browser.verifierSha256 === 'string' && rawVerifierPins.includes(browser.verifierSha256),
    'Unknown raw E4B browser verifier.'
  );
  assertE4bBrowserProof(browser.proof);
  assertDigest(browser.journalSha256);
  const metrics = record(browser.metrics, 'Official E4B metrics are missing.');
  assert.equal(metrics.questions, e4bCohort.questions);
  assert.deepEqual(metrics.cohort, e4bCohort, 'Declared E4B score scope differs.');
  assert.equal(metrics.meetsUpstreamMetricThresholds, true);
  const {top1Agreement, meanAbsDp} = metrics;
  assert.ok(typeof top1Agreement === 'number' && top1Agreement >= 0.98 && top1Agreement <= 1);
  assert.ok(typeof meanAbsDp === 'number' && meanAbsDp >= 0 && meanAbsDp <= 0.02);
}

export function assertReleaseTree(git: (...args: string[]) => Buffer) {
  git('merge-base', '--is-ancestor', e4bPin.sourceCommit, 'HEAD');
  const artifacts = git(
    'diff',
    '--no-renames',
    '--name-only',
    '-z',
    e4bPin.sourceCommit,
    'HEAD',
    '--',
    'packages/web-decision',
    'pnpm-lock.yaml',
    'pnpm-workspace.yaml',
    'scripts/tvm-browser-runtime.mk'
  );
  assert.equal(artifacts.length, 0, '0.9 source differs from the exact tested package.');
  const before = JSON.parse(git('cat-file', 'blob', e4bPin.sourceCommit + ':package.json').toString());
  const after = JSON.parse(git('cat-file', 'blob', 'HEAD:package.json').toString());
  const test = 'scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts';
  const previous = before.scripts['test:quality:release'];
  const registrations = (command: string) => command.split(/\s+/u).filter((argument) => argument === test).length;
  assert.ok(registrations(previous) <= 1, 'The E4B gate test must run exactly once in release quality CI.');
  const command =
    registrations(previous) === 1 ? previous : previous.replace(' tests/browser/', ` ${test} tests/browser/`);
  assert.equal(registrations(command), 1, 'The E4B gate test must run in release quality CI.');
  assert.equal(after.scripts['test:quality:release'], command, 'The E4B gate test must run in release quality CI.');
  after.scripts['test:quality:release'] = before.scripts['test:quality:release'];
  assert.deepEqual(after, before, 'The root package build inputs differ from the tested source.');
}

export function checkCommittedE4bReceipt(workspace: string) {
  const git = (...args: string[]) =>
    execFileSync('git', ['--no-optional-locks', '--no-replace-objects', ...args], {
      cwd: workspace,
      env: gitEnvironmentFor(workspace),
      maxBuffer: 4 * 1024 * 1024
    });
  assertReleaseTree(git);
  assert.ok(reviewedReceiptPins.length === 1, 'No reviewed committed 0.9 E4B GPU evidence receipt is pinned.');
  assert.match(git('ls-tree', 'HEAD', '--', e4bEvidencePath).toString(), /^100644 blob [a-f0-9]{40}\t/u);
  const bytes = git('cat-file', 'blob', 'HEAD:' + e4bEvidencePath);
  assert.equal(sha256(bytes), reviewedReceiptPins[0], 'Committed E4B evidence differs from its reviewed digest.');
  assertE4bReceipt(JSON.parse(bytes.toString('utf8')));
  return {status: 'committed-e4b-evidence-pin-verified', archiveSha256: e4bPin.archive.sha256, releaseApproved: false};
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [mode, inputPath, output, ...extra] = process.argv.slice(2);
  assert.ok(extra.length === 0);
  if (mode === '--check-committed') {
    assert.equal(inputPath, undefined);
    console.log(JSON.stringify(checkCommittedE4bReceipt(fileURLToPath(new URL('../../', import.meta.url)))));
  } else {
    assert.ok((mode === '--native-only' || mode === '--verify') && inputPath && output);
    const input = JSON.parse(await readFile(inputPath, 'utf8')) as NativeInput & {browser?: BrowserInput};
    assert.equal(
      Boolean(input.browser),
      mode === '--verify',
      'The full verification command requires real browser evidence.'
    );
    const result = await inspectExactE4b(input);
    await writeFile(output, JSON.stringify(result, null, 2) + '\n', {flag: 'wx'});
    console.log(result.status);
  }
}

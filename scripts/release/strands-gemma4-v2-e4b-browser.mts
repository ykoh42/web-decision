import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {lstat, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {record, sha256} from './curated-gpu-evidence.mjs';
import {e4bCohort, e4bPin, rawVerifierPins} from './strands-gemma4-v2-e4b-policy.mjs';
import {
  assertGemmaV2RawProbabilities,
  gemma4V2Agreement,
  readGemmaCandidate
} from './strands-gemma4-v2-conformance.mjs';

export const browserEncoding = 'chromium-cdp-unrounded-fp32';
export type Span = {from: number; to: number};

export function assertE4bShardCoverage(shards: readonly Span[]) {
  assert.ok(shards.length > 0 && shards.length <= e4bCohort.requests, 'No complete E4B shards supplied.');
  let next = 0;
  let range = 0;
  for (const {from, to} of shards) {
    const interval = e4bCohort.ranges[range];
    assert.ok(interval, 'Unexpected E4B shard beyond the declared subset.');
    assert.equal(from, next, 'Missing, duplicate or out-of-order E4B shard.');
    assert.ok(Number.isSafeInteger(to) && to > from && to <= interval.to, 'Invalid E4B shard bounds.');
    if (to === interval.to) range++;
    next = to === interval.to ? (e4bCohort.ranges[range]?.from ?? to) : to;
  }
  assert.equal(range, e4bCohort.ranges.length, 'Incomplete E4B declared subset.');
}

type RawRow = {
  line: number;
  goldenRowSha256: string;
  requestSha256: string;
  questions: Record<string, {probabilities: number[]}>;
};
type Proof = {producerSha256: string; startedSha256: string; completeSha256: string; processSha256: string};
type SeedProof = {producerSha256: string; reportSha256: string; processSha256: string; sealSha256: string};
type ShardProof = Span & Proof & {journalSha256: string; transport: 'verified-warm-cache'; seed: SeedProof};
type BrowserProof = {
  schema: 'e4b-v2-declared-subset-browser-verification-v3';
  cohort: typeof e4bCohort;
  encoding: typeof browserEncoding;
  sourceCommit: string;
  archive: typeof e4bPin.archive;
  scorerSha256: string;
  browser: string;
  hardware: {fallback: false; vendor: string; architecture: string};
  checks: Proof & {requests: 3; transport: 'seeded-warm-checks'; seed: SeedProof};
  offline: Proof & {
    transport: 'seeded-warm-offline-restart';
    seed: SeedProof;
    restarted: true;
    ranges: number;
    bytes: number;
    successfulInferenceHttpResponses: 0;
  };
  remote: Proof & {
    browserHuggingFace: true;
    freshProfile: true;
    allPinnedCacheBodiesRehashed: true;
    ranges: number;
    weightBytes: number;
    cacheEntries: number;
    cacheBytes: number;
    firstCachedRangeSha256: string;
    planSha256: string;
    sealSha256: string;
  };
  shards: ShardProof[];
};

function assertDigest(value: unknown) {
  assert.match(typeof value === 'string' ? value : '', /^[a-f0-9]{64}$/u);
}

function assertProof(value: Proof) {
  for (const name of ['producerSha256', 'startedSha256', 'completeSha256', 'processSha256'] as const)
    assertDigest(value[name]);
}

function assertSeedProof(value: SeedProof) {
  assert.ok(value && typeof value === 'object', 'Missing independently verified seed evidence.');
  assert.deepEqual(Object.keys(value).sort(), ['processSha256', 'producerSha256', 'reportSha256', 'sealSha256']);
  for (const name of ['producerSha256', 'reportSha256', 'processSha256', 'sealSha256'] as const)
    assertDigest(value[name]);
}

export function assertE4bBrowserProof(value: unknown): BrowserProof {
  const proof = record(value, 'Missing raw E4B browser verification.') as unknown as BrowserProof;
  assert.equal(proof.schema, 'e4b-v2-declared-subset-browser-verification-v3');
  assert.deepEqual(proof.cohort, e4bCohort, 'Incorrect E4B cohort scope or selection.');
  assert.equal(proof.encoding, browserEncoding);
  assert.equal(proof.sourceCommit, e4bPin.sourceCommit);
  assert.deepEqual(proof.archive, e4bPin.archive);
  assert.equal(proof.scorerSha256, e4bPin.scorer.sha256);
  assert.match(proof.browser, /^(?:Chromium|Chrome|HeadlessChrome)\/\d+(?:\.\d+){3}$/u);
  assert.equal(proof.hardware.fallback, false);
  assert.ok(proof.hardware.vendor.trim() && proof.hardware.architecture.trim());
  assert.doesNotMatch(proof.hardware.vendor + proof.hardware.architecture, /software|swiftshader|llvmpipe|lavapipe/iu);
  assertProof(proof.checks);
  assert.equal(proof.checks.requests, 3);
  assert.equal(proof.checks.transport, 'seeded-warm-checks');
  assertSeedProof(proof.checks.seed);
  assertProof(proof.offline);
  assert.equal(proof.offline.transport, 'seeded-warm-offline-restart');
  assertSeedProof(proof.offline.seed);
  assert.equal(proof.offline.restarted, true);
  assert.equal(proof.offline.ranges, e4bPin.offlineRanges);
  assert.equal(proof.offline.bytes, e4bPin.offlineRangeBytes);
  assert.equal(proof.offline.successfulInferenceHttpResponses, 0);
  const seed = assertDirectColdProof(proof.remote);
  assert.deepEqual(proof.checks.seed, seed, 'Checks must reuse the same exact cold seed.');
  assert.deepEqual(proof.offline.seed, seed, 'Offline must reuse the same exact cold seed.');
  assertE4bShardCoverage(proof.shards);
  assertUniqueRuns(proof);
  for (const shard of proof.shards) {
    assertProof(shard);
    assertDigest(shard.journalSha256);
    assert.equal(shard.transport, 'verified-warm-cache');
    assertSeedProof(shard.seed);
    assert.deepEqual(shard.seed, seed, 'Shard must reuse the same exact cold seed.');
  }
  return proof;
}

function assertDirectColdProof(value: BrowserProof['remote']): SeedProof {
  assertProof(value);
  assert.equal(value.browserHuggingFace, true, 'Separate direct Chromium HF evidence is required.');
  assert.equal(value.freshProfile, true);
  assert.equal(value.allPinnedCacheBodiesRehashed, true);
  assert.equal(value.ranges, e4bPin.offlineRanges);
  assert.equal(value.weightBytes, e4bPin.offlineRangeBytes);
  assert.equal(value.cacheEntries, e4bPin.cold.cacheEntries);
  assert.equal(value.cacheBytes, e4bPin.cold.cacheBytes);
  assert.equal(value.firstCachedRangeSha256, e4bPin.checkpoint.firstRangeSha256, 'Wrong first cached range SHA.');
  assert.equal(value.planSha256, e4bPin.cold.planSha256);
  assert.equal(value.producerSha256, e4bPin.cold.producerSha256);
  assertDigest(value.sealSha256);
  return {
    producerSha256: value.producerSha256,
    reportSha256: value.completeSha256,
    processSha256: value.processSha256,
    sealSha256: value.sealSha256
  };
}

function assertUniqueRuns(proof: BrowserProof) {
  const runs = [proof.checks, proof.offline, proof.remote, ...proof.shards];
  assert.equal(
    new Set(runs.map(({completeSha256}) => completeSha256)).size,
    runs.length,
    'Browser run reused across incompatible scopes.'
  );
  assert.equal(
    new Set(runs.map(({processSha256}) => processSha256)).size,
    runs.length,
    'Duplicate browser process receipt.'
  );
}

export const RAW_VERIFIER_TIMEOUT_MS = 30 * 60 * 1000;

/** Called only after the verifier code has passed its reviewed hash check. */
export function executeVerifierProcess(
  executable: string,
  args: string[],
  env: NodeJS.ProcessEnv,
  timeout = RAW_VERIFIER_TIMEOUT_MS
) {
  return execFileSync(process.execPath, [executable, ...args], {
    env,
    encoding: 'utf8',
    timeout,
    maxBuffer: 4 * 1024 * 1024
  });
}

async function runPinnedVerifier(path: string, evidence: string, source: string, archive: string, installed: string) {
  const info = await lstat(path);
  assert.ok(info.isFile() && info.nlink === 1 && info.size <= 8 * 1024 * 1024);
  const code = await readFile(path);
  const verifierSha256 = sha256(code);
  assert.ok(rawVerifierPins.includes(verifierSha256), 'No reviewed E4B raw verifier pin matches.');
  const scratch = await mkdtemp(join(tmpdir(), 'e4b-release-check-'));
  try {
    const executable = join(scratch, 'verify.mjs');
    const journal = join(scratch, 'journal.jsonl');
    await writeFile(executable, code, {flag: 'wx'});
    const env = {...process.env};
    delete env.NODE_OPTIONS;
    const proof = executeVerifierProcess(executable, [evidence, source, archive, installed, journal], env);
    return {
      proof: assertE4bBrowserProof(JSON.parse(proof)),
      verifierSha256,
      journal: await readFile(journal)
    };
  } finally {
    await rm(scratch, {recursive: true});
  }
}

function parseLines(bytes: Uint8Array) {
  const text = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
  assert.ok(text.endsWith('\n'));
  return text.slice(0, -1).split('\n');
}

export function assertE4bRawRow(expected: string, observed: string, line: number) {
  const golden = JSON.parse(expected);
  const row = JSON.parse(observed) as RawRow;
  assert.equal(JSON.stringify(row), observed, 'Raw E4B JSONL must preserve the exact producer encoding.');
  assert.equal(row.line, line);
  assert.equal(row.goldenRowSha256, sha256(Buffer.from(expected)));
  assert.equal(row.requestSha256, sha256(Buffer.from(JSON.stringify(golden.request))));
  assert.deepEqual(Object.keys(row.questions), Object.keys(golden.questions));
  for (const {probabilities} of Object.values(row.questions))
    assert.ok(Math.abs(probabilities.reduce((sum, p) => sum + p, 0) - 1) <= 1e-6);
  return JSON.stringify({line, questions: golden.questions});
}

export function scoreE4bRows(golden: Uint8Array, journal: Uint8Array, shards: readonly ShardProof[]) {
  assert.equal(sha256(golden), e4bPin.goldenSha256);
  assertE4bShardCoverage(shards);
  const original = parseLines(golden);
  const observed = parseLines(journal);
  assert.equal(original.length, e4bCohort.sourceRequests);
  assert.equal(observed.length, e4bCohort.requests);
  let offset = 0;
  const checked = shards.flatMap(({from, to, journalSha256}) => {
    const rows = observed.slice(offset, offset + to - from);
    offset += to - from;
    const bytes = Buffer.from(rows.join('\n') + '\n');
    assert.equal(sha256(bytes), journalSha256, 'Combined raw rows do not match the original shard journal.');
    return rows.map((row, index) => assertE4bRawRow(original[from + index]!, row, from + index));
  });
  const reference = readGemmaCandidate(Buffer.from(checked.join('\n')));
  const candidate = readGemmaCandidate(journal);
  assertGemmaV2RawProbabilities(candidate);
  const metrics = gemma4V2Agreement(reference, candidate);
  assert.equal(metrics.questions, e4bCohort.questions);
  assert.equal(metrics.meetsUpstreamMetricThresholds, true);
  return {...metrics, cohort: e4bCohort};
}

export async function verifyE4bBrowser(input: {
  verifier: string;
  evidence: string;
  golden: string;
  source: string;
  archive: string;
  installed: string;
}) {
  const {proof, verifierSha256, journal} = await runPinnedVerifier(
    input.verifier,
    input.evidence,
    input.source,
    input.archive,
    input.installed
  );
  const metrics = scoreE4bRows(await readFile(input.golden), journal, proof.shards);
  return {proof, verifierSha256, journalSha256: sha256(journal), metrics};
}

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {archiveIdentity, record} from './curated-gpu-evidence.mts';
import {validateGemmaV2CpuReferences} from './strands-gemma4-v2-source-reference.mts';
import type {ArchiveInfo} from './verify-release-evidence.ts';
import {findGemmaV2ScorerPin} from '../../tests/browser/gemma-v2-raw-capture.mts';
import {
  gemmaV2ArchiveTokenizerSha256,
  verifyGemmaV2ScorerResources
} from '../../tests/browser/gemma-v2-exact-archive-page.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';

const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');

function assertAnswerProbabilities(answer: Record<string, unknown>) {
  const probabilities = record(answer.probabilities, 'Missing answer probabilities');
  for (const value of [...Object.values(probabilities), answer.confidence])
    assert.ok(
      typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1,
      'Invalid probability or confidence'
    );
}

function compareShape(actual: unknown, expected: unknown, differences: number[]) {
  if (typeof expected === 'number') {
    assert.ok(typeof actual === 'number' && Number.isFinite(actual) && Number.isFinite(expected));
    differences.push(Math.abs(actual - expected));
  } else if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual) && actual.length === expected.length);
    expected.forEach((item, index) => compareShape(actual[index], item, differences));
  } else if (expected && typeof expected === 'object') {
    const a = record(actual, 'Missing answer object');
    const e = expected as Record<string, unknown>;
    assert.deepEqual(Object.keys(a).sort(), Object.keys(e).sort());
    for (const key of Object.keys(e)) compareShape(a[key], e[key], differences);
  } else assert.equal(actual, expected);
}

export function verifyOnlineShort(online: Record<string, unknown>, cpu: Buffer) {
  const reference = validateGemmaV2CpuReferences(cpu)['text-1024']!;
  assert.equal(online.shortRequestSha256, reference.requestSha256);
  const actual = record(online.short, 'Missing actual online inference');
  assert.equal(actual.model, 'strands-decider-e2b-gemma4-v2-2611');
  assert.deepEqual(actual.usage, {input_tokens: reference.inputTokens, output_tokens: reference.outputTokens});
  const answers = record(actual.answers, 'Missing online answers');
  assert.deepEqual(Object.keys(answers), [reference.questionName]);
  const differences: number[] = [];
  assertAnswerProbabilities(record(answers[reference.questionName], 'Missing online answer'));
  compareShape(answers[reference.questionName], reference.result, differences);
  return {requestSha256: reference.requestSha256, maxDelta: Math.max(0, ...differences)};
}

export function assertA640LongReference(data: Record<string, unknown>, cpu: Buffer) {
  assert.equal(data.modelId, 'strands-decider-e2b-gemma4-v2-2611');
  const refs = validateGemmaV2CpuReferences(cpu);
  const expected = refs['text-32768']!;
  assert.equal(data.requestSha256, expected.requestSha256);
  assert.equal(data.referenceSha256, '698422709834f58bea9e96d72a191391899b5c4b72d75cf141f8826671053991');
  const actual = record(data.actual, 'Missing 32K actual response');
  assert.equal(actual.model, data.modelId);
  assert.deepEqual(actual.usage, {input_tokens: 32768, output_tokens: 1});
  const answers = record(actual.answers, 'Missing 32K answers');
  assert.deepEqual(Object.keys(answers), [expected.questionName]);
  const answer = record(answers[expected.questionName], 'Missing 32K answer');
  const reference = record(expected.result, 'Missing CPU reference answer');
  assert.equal(answer.type, 'choice');
  assert.equal(answer.choice, reference.choice);
  assertAnswerProbabilities(answer);
  const differences: number[] = [];
  compareShape(answer, reference, differences);
  const fixture = record(JSON.parse(cpu.toString('utf8')), 'Missing CPU fixture');
  const longCase = record(record(fixture.cases, 'Missing CPU cases')['text-32768'], 'Missing CPU 32K case');
  assert.ok(typeof longCase.resultJson === 'string');
  const expectedReference = JSON.parse(longCase.resultJson);
  assert.deepEqual(data.reference, expectedReference);
  return {expected, answer, maxDelta: Math.max(0, ...differences)};
}

/** Verify 32K content and delivered files. Transport and stage exits are separate mandatory checks. */
export async function verifyA640LongRecord(report: unknown, rawBytes: Buffer, archive: ArchiveInfo, cpu: Buffer) {
  const data = record(report, 'Invalid 32K attachment');
  const raw = record(JSON.parse(rawBytes.toString('utf8')), 'Invalid original 32K JSON');
  assert.equal(data.raw32kSha256, sha256(rawBytes));
  for (const [key, value] of Object.entries(raw)) assert.deepEqual(data[key], value, `32K raw ${key} differs.`);
  assert.deepEqual(data.archive, a640LongIdentity.archive);
  assert.deepEqual(archiveIdentity(archive), a640LongIdentity.archive);
  assert.equal(data.sourceCommit, a640LongIdentity.sourceCommit);
  assert.equal(data.releaseApproved, false);
  assert.equal(data.schemaVersion, 1);
  assert.equal(data.source, 'pinned-upstream');
  assert.equal(data.sourceRevision, 'c3c845782095b31d438963ac2afcdfe41b49f757');
  assert.equal(data.checkpointRevision, 'a5f32ea1bffe2e91c25c0c641d444e8115e28212');
  assert.equal(data.archiveSha256, a640LongIdentity.archive.sha256);
  assert.equal(data.bundleSha256, a640LongIdentity.archive.bundleSha256);
  assert.equal(data.packageVersion, '0.9.0');
  assert.equal(data.modelId, 'strands-decider-e2b-gemma4-v2-2611');
  const {expected, answer, maxDelta} = assertA640LongReference(data, cpu);
  const scorer = await findGemmaV2ScorerPin(archive.installedRoot, archive.archiveFiles);
  assert.equal(scorer.sha256, '8085064019fd3c3a3fc2afd3c429a4ed9487d8f7cb7d6315e84e266be3a28058');
  assert.deepEqual(data.scorer, scorer);
  const transport = record(data.transport, 'Missing exact archive transport');
  assert.equal(transport.tokenizerServed, true);
  assert.equal(transport.tokenizerSha256, gemmaV2ArchiveTokenizerSha256);
  await verifyGemmaV2ScorerResources(
    archive.installedRoot,
    archive.archiveFiles,
    record(transport.served, 'Missing served resource hashes'),
    scorer.path
  );
  const browser = record(data.browser, 'Missing browser');
  const adapter = record(data.adapter, 'Missing adapter');
  const hardware = record(data.hardware, 'Missing hardware');
  assert.equal(browser.name, 'chromium');
  assert.ok(typeof browser.version === 'string' && browser.version);
  assert.equal(adapter.isFallbackAdapter, false);
  assert.equal(hardware.status, 'Hardware accelerated');
  assert.ok(typeof hardware.renderer === 'string' && hardware.renderer);
  return {
    browser,
    adapter,
    hardware,
    maxDelta,
    sample: {
      requestSha256: expected.requestSha256,
      inputTokens: expected.inputTokens,
      outputTokens: expected.outputTokens,
      imageCount: 0,
      result: answer
    }
  };
}

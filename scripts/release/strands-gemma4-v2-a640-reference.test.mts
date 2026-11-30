import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
import {assertA640LongReference, verifyOnlineShort} from './strands-gemma4-v2-a640-long-record.mts';
import {validateGemmaV2CpuReferences} from './strands-gemma4-v2-source-reference.mts';

test('pinned Python 32K result and synthetic public output retain their own model identities', async () => {
  const cpu = await readFile('tests/fixtures/strands-gemma4-v2-upstream-cpu-reference.json');
  const refs = validateGemmaV2CpuReferences(cpu);
  const original = JSON.parse(JSON.parse(cpu.toString()).cases['text-32768'].resultJson);
  const data = {
    modelId: 'strands-decider-e2b-gemma4-v2-2611',
    requestSha256: refs['text-32768']!.requestSha256,
    referenceSha256: '698422709834f58bea9e96d72a191391899b5c4b72d75cf141f8826671053991',
    reference: original,
    actual: {...original, model: 'strands-decider-e2b-gemma4-v2-2611'}
  };
  assert.equal(original.model, 'strands-e2b-v2');
  assert.equal(assertA640LongReference(data, cpu).maxDelta, 0);
  for (const value of [0, 1]) {
    const answer = {
      ...original.answers.q,
      probabilities: {...original.answers.q.probabilities, yes: value},
      confidence: value
    };
    assert.doesNotThrow(() => assertA640LongReference({...data, actual: {...data.actual, answers: {q: answer}}}, cpu));
  }
  for (const value of [-0.1, 1.1]) {
    const answer = {...original.answers.q, probabilities: {...original.answers.q.probabilities, yes: value}};
    assert.throws(
      () => assertA640LongReference({...data, actual: {...data.actual, answers: {q: answer}}}, cpu),
      /Invalid probability or confidence/
    );
  }
  assert.throws(
    () =>
      assertA640LongReference(
        {...data, actual: {...data.actual, answers: {q: {...original.answers.q, confidence: 1.2}}}},
        cpu
      ),
    /Invalid probability or confidence/
  );
  assert.throws(() => assertA640LongReference({...data, reference: {...original, model: data.modelId}}, cpu));
  assert.throws(() => assertA640LongReference({...data, requestSha256: '0'.repeat(64)}, cpu));
  assert.throws(() =>
    assertA640LongReference({...data, actual: {...data.actual, usage: {input_tokens: 1, output_tokens: 1}}}, cpu)
  );
  const short = refs['text-1024']!;
  const online = {
    shortRequestSha256: short.requestSha256,
    short: {
      model: data.modelId,
      answers: {[short.questionName]: short.result},
      usage: {input_tokens: short.inputTokens, output_tokens: short.outputTokens}
    }
  };
  assert.equal(verifyOnlineShort(online, cpu).maxDelta, 0);
  const shortAnswer = short.result as {probabilities: Record<string, number>; confidence: number};
  assert.throws(
    () =>
      verifyOnlineShort(
        {...online, short: {...online.short, answers: {[short.questionName]: {...shortAnswer, confidence: -0.1}}}},
        cpu
      ),
    /Invalid probability or confidence/
  );
  assert.throws(() => verifyOnlineShort({...online, shortRequestSha256: '0'.repeat(64)}, cpu));
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {assertReceiptAttachment} from './strands-gemma4-v1-e4b-candidate.mjs';

function fixture() {
  const receipt = {sourceCommit: 'revision', archive: {sha256: 'digest'}, releaseApproved: false};
  const attachment = {
    name: 'receipt.json',
    contentType: 'application/json',
    body: Buffer.from(JSON.stringify(receipt)).toString('base64')
  };
  const result = {status: 'passed', errors: [], attachments: [attachment]};
  const report = {
    stats: {expected: 1, unexpected: 0, skipped: 0, flaky: 0},
    suites: [{specs: [{tests: [{results: [result]}]}]}]
  };
  return {receipt, attachment, result, report};
}

test('binds a passed Playwright attachment to its exact receipt', () => {
  const {report, receipt} = fixture();
  assert.doesNotThrow(() => assertReceiptAttachment(report, receipt, 'receipt.json'));
  assert.throws(() => assertReceiptAttachment(report, {...receipt, sourceCommit: 'other'}, 'receipt.json'));
  assert.throws(() => assertReceiptAttachment(report, receipt, 'other.json'));
});

test('rejects skipped, failed, repeated or unattached test runs', () => {
  const {report, receipt, result} = fixture();
  report.stats.skipped = 1;
  assert.throws(() => assertReceiptAttachment(report, receipt, 'receipt.json'));
  report.stats.skipped = 0;
  result.status = 'failed';
  assert.throws(() => assertReceiptAttachment(report, receipt, 'receipt.json'));
  result.status = 'passed';
  result.attachments = [];
  assert.throws(() => assertReceiptAttachment(report, receipt, 'receipt.json'));
  report.suites[0]!.specs[0]!.tests[0]!.results.push(result);
  assert.throws(() => assertReceiptAttachment(report, receipt, 'receipt.json'));
});

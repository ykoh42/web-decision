import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {test} from 'node:test';
import {
  assertE4bBrowserProof,
  assertE4bRawRow,
  assertE4bShardCoverage,
  browserEncoding,
  executeVerifierProcess,
  RAW_VERIFIER_TIMEOUT_MS,
  scoreE4bRows
} from './strands-gemma4-v2-e4b-browser.mjs';
import {sha256} from './curated-gpu-evidence.mjs';
import {
  e4bCohort,
  e4bEvidencePath,
  e4bPin,
  rawVerifierPins,
  reviewedReceiptPins
} from './strands-gemma4-v2-e4b-policy.mjs';
import {readPinnedGemma4V2Subset} from './strands-gemma4-v2-conformance.mjs';
import {
  assertE4bReceipt,
  assertReleaseTree,
  checkCommittedE4bReceipt
} from './strands-gemma4-v2-e4b-release-evidence.mjs';

function hash(id: number) {
  return id.toString(16).padStart(64, '0');
}
function run(id: number) {
  return {
    producerSha256: hash(id),
    startedSha256: hash(id + 1),
    completeSha256: hash(id + 2),
    processSha256: hash(id + 3)
  };
}

function shape() {
  const remote = {
    ...run(48),
    producerSha256: e4bPin.cold.producerSha256,
    browserHuggingFace: true,
    freshProfile: true,
    allPinnedCacheBodiesRehashed: true,
    ranges: e4bPin.offlineRanges,
    weightBytes: e4bPin.offlineRangeBytes,
    cacheEntries: e4bPin.cold.cacheEntries,
    cacheBytes: e4bPin.cold.cacheBytes,
    firstCachedRangeSha256: e4bPin.checkpoint.firstRangeSha256,
    planSha256: e4bPin.cold.planSha256,
    sealSha256: hash(99)
  };
  const seed = {
    producerSha256: remote.producerSha256,
    reportSha256: remote.completeSha256,
    processSha256: remote.processSha256,
    sealSha256: remote.sealSha256
  };
  return {
    schema: 'e4b-v2-declared-subset-browser-verification-v3',
    cohort: e4bCohort,
    encoding: browserEncoding,
    sourceCommit: e4bPin.sourceCommit,
    archive: {...e4bPin.archive},
    scorerSha256: e4bPin.scorer.sha256,
    browser: 'Chrome/158.0.8127.18',
    hardware: {fallback: false, vendor: 'apple', architecture: 'metal-3'},
    checks: {...run(16), requests: 3, transport: 'seeded-warm-checks', seed},
    offline: {
      ...run(32),
      transport: 'seeded-warm-offline-restart',
      seed,
      restarted: true,
      ranges: e4bPin.offlineRanges,
      bytes: e4bPin.offlineRangeBytes,
      successfulInferenceHttpResponses: 0
    },
    remote,
    shards: [
      {...run(64), from: 0, to: 300, journalSha256: hash(69), transport: 'verified-warm-cache', seed},
      {
        ...run(80),
        from: 430,
        to: 490,
        journalSha256: hash(85),
        transport: 'verified-warm-cache',
        seed
      }
    ]
  };
}

test('matches the same pinned choice of physical rows as the E2B release', () => {
  const prior = readFileSync(new URL('../../tests/fixtures/strands-gemma4-v2-official-subset.json', import.meta.url));
  const rows = readPinnedGemma4V2Subset(prior);
  assert.equal(sha256(prior), e4bCohort.selectionSha256);
  assert.deepEqual(
    rows,
    e4bCohort.ranges.flatMap(({from, to}) => Array.from({length: to - from}, (_, i) => from + i))
  );
  assert.equal(rows.length, 360);
});

test('requires exact selected spans and rejects missing, repeated, reordered and omitted rows', () => {
  const first = {from: 0, to: 100};
  const middle = {from: 100, to: 300};
  const last = {from: 430, to: 490};
  assert.doesNotThrow(() => assertE4bShardCoverage([first, middle, last]));
  assert.throws(() => assertE4bShardCoverage([]), /No complete/u);
  assert.throws(() => assertE4bShardCoverage([first, middle]), /Incomplete/u);
  assert.throws(() => assertE4bShardCoverage([first, first, middle, last]), /duplicate/u);
  assert.throws(() => assertE4bShardCoverage([middle, first, last]), /out-of-order/u);
  assert.throws(() => assertE4bShardCoverage([first, {...middle, to: 490}]), /bounds/u);
  assert.throws(() => assertE4bShardCoverage([first, middle, {...last, from: 429}]), /Missing/u);
  assert.throws(() => assertE4bShardCoverage([first, middle, {...last, to: 489}]), /Incomplete/u);
  assert.throws(() => assertE4bShardCoverage([{from: 0, to: 490}]), /bounds/u);
});

test('checks browser proof scopes independently and rejects archive substitution', () => {
  const original = shape();
  assert.doesNotThrow(() => assertE4bBrowserProof(original));
  assert.throws(() => assertE4bBrowserProof({...original, schema: 'e4b-v2-raw-browser-verification-v1'}));
  assert.throws(() => assertE4bBrowserProof({...original, cohort: {...e4bCohort, scope: 'full-corpus'}}), /cohort/u);
  assert.throws(() =>
    assertE4bBrowserProof({
      ...original,
      archive: {...original.archive, sha256: '69574de135185770ba825f58b4ce294b0d2e0189a72a22e4dd8ba7e030b6a923'}
    })
  );
  assert.throws(() => assertE4bBrowserProof({...original, archive: {...original.archive, sha256: hash(1)}}));
  assert.throws(() => assertE4bBrowserProof({...original, sourceCommit: hash(2)}));
  assert.throws(() => assertE4bBrowserProof({...original, hardware: {...original.hardware, fallback: true}}));
  assert.throws(() => assertE4bBrowserProof({...original, offline: {...original.offline, restarted: false}}));
  assert.throws(() => assertE4bBrowserProof({...original, offline: {...original.offline, ranges: 9168}}));
  assert.throws(() =>
    assertE4bBrowserProof({...original, offline: {...original.offline, successfulInferenceHttpResponses: 1}})
  );
  assert.throws(
    () => assertE4bBrowserProof({...original, remote: {...original.remote, browserHuggingFace: false}}),
    /Separate/u
  );
  assert.throws(
    () =>
      assertE4bBrowserProof({
        ...original,
        remote: {
          ...original.remote,
          firstCachedRangeSha256: '9ac40ad805620982e981f0205e131dc082fcebf4322d293f0ce9d0b0bf22707e'
        }
      }),
    /first cached range/u
  );
});

test('rejects one-range or previous-candidate evidence, partial cold coverage and a different warm seed', () => {
  const original = shape();
  for (const remote of [
    {...original.remote, freshProfile: false},
    {...original.remote, ranges: 1, weightBytes: 4 * 1024 ** 2},
    {...original.remote, allPinnedCacheBodiesRehashed: false},
    {...original.remote, cacheEntries: e4bPin.cold.cacheEntries - 1},
    {...original.remote, cacheBytes: e4bPin.cold.cacheBytes - 1},
    {...original.remote, producerSha256: hash(100)},
    {...original.remote, producerSha256: '671b96917991c6eabc73f655b2574f1bc3145898a53abc2c623365fb399e1f1b'},
    {...original.remote, planSha256: hash(100)}
  ])
    assert.throws(() => assertE4bBrowserProof({...original, remote}));
  const [first, second] = original.shards;
  assert.throws(
    () =>
      assertE4bBrowserProof({
        ...original,
        shards: [first, {...second, seed: {...second!.seed, sealSha256: hash(100)}}]
      }),
    /same exact cold seed/u
  );
  assert.throws(() =>
    assertE4bBrowserProof({
      ...original,
      archive: {...original.archive, sha256: '0a6e933f65d0f3677e20cdc54acb8ae2a20439004de12a3190462292d2c0278b'}
    })
  );
  assert.throws(() =>
    assertE4bBrowserProof({
      ...original,
      archive: {...original.archive, sha256: 'a38334b5ce8979eaa75dc0a32242f35afebe01ff9b76341fefd9dd62dc0b19fb'}
    })
  );
});

test('rejects earlier cde1 source, archive, package tree, bundle and scorer evidence', () => {
  const original = shape();
  const old = {
    source: '3c0488083eb70968c67f08d737dbeb216c3550fd',
    archive: 'cde1c91762dc5f830d3e429ca8593a00dc40799e6cbf4d2a4c5b874d1c074128',
    tree: '7d4356b796c5edde1d5bb1fea7dc382b9ddcdd1de8584d6068b639c70a062a0f',
    bundle: 'd017e5ff4f3ce07363bcf4666913d011cf9b1c235587a128c9753263b7e9dad8',
    scorer: 'c2c4ddefb5de3ea6253d8e9186188c9c527e02be28bfba8370585c895f1de273'
  };
  assert.throws(() => assertE4bBrowserProof({...original, sourceCommit: old.source}));
  assert.throws(() => assertE4bBrowserProof({...original, archive: {...original.archive, sha256: old.archive}}));
  assert.throws(() =>
    assertE4bBrowserProof({...original, archive: {...original.archive, packageTreeSha256: old.tree}})
  );
  assert.throws(() => assertE4bBrowserProof({...original, archive: {...original.archive, bundleSha256: old.bundle}}));
  assert.throws(() => assertE4bBrowserProof({...original, scorerSha256: old.scorer}));
  for (const pins of [rawVerifierPins, reviewedReceiptPins]) {
    assert.equal(new Set(pins).size, pins.length);
    for (const pin of pins) assert.match(pin, /^[a-f0-9]{64}$/u);
  }
  assert.ok(reviewedReceiptPins.length <= 1);
});

test('rejects cache reuse without seed evidence and reused browser process receipts', () => {
  const original = shape();
  for (const lane of ['checks', 'offline'] as const) {
    assert.throws(() => assertE4bBrowserProof({...original, [lane]: {...original[lane], seed: undefined}}));
    assert.throws(() => assertE4bBrowserProof({...original, [lane]: {...original[lane], seed: run(96)}}));
    assert.throws(() => assertE4bBrowserProof({...original, [lane]: {...original[lane], transport: 'hf-broker'}}));
  }
  const [cold, warm] = original.shards;
  assert.throws(() => assertE4bBrowserProof({...original, shards: [cold, {...warm, seed: undefined}]}));
  assert.throws(() => assertE4bBrowserProof({...original, shards: [cold, {...warm, seed: run(96)}]}));
  assert.throws(
    () => assertE4bBrowserProof({...original, shards: [cold, {...warm, processSha256: cold!.processSha256}]}),
    /Duplicate browser process/u
  );
  assert.throws(
    () =>
      assertE4bBrowserProof({
        ...original,
        offline: {...original.offline, completeSha256: original.checks.completeSha256}
      }),
    /reused/u
  );
});

test('refuses native-only, fabricated authority or substituted golden data', () => {
  assert.throws(() => assertE4bReceipt({status: 'native-verified-browser-evidence-pending'}));
  const unknownVerifier = Array.from({length: rawVerifierPins.length + 1}, (_, i) => hash(i + 10)).find(
    (candidate) => !rawVerifierPins.includes(candidate)
  );
  assert.ok(unknownVerifier);
  const receipt = {
    modelId: e4bPin.modelId,
    sourceCommit: e4bPin.sourceCommit,
    archive: e4bPin.archive,
    status: 'reviewable-exact-e4b-model-evidence',
    releaseApproved: false,
    native: e4bPin.native,
    browser: {proof: shape(), verifierSha256: unknownVerifier}
  };
  assert.throws(() => assertE4bReceipt(receipt), /Unknown raw E4B browser verifier/u);
  assert.throws(() => assertE4bReceipt({...receipt, native: [e4bPin.native[0]]}), /original independent native/u);
  assert.throws(() => scoreE4bRows(Buffer.from('{}\n'), Buffer.from('{}\n'), []));
});

test('synthetic committed evidence requires both reviewed pins and rejects tampering', () => {
  const dir = mkdtempSync(join(tmpdir(), 'e4b-synthetic-pin-test-'));
  const verifierPins = rawVerifierPins as string[];
  const receiptPins = reviewedReceiptPins as string[];
  const previousVerifierPins = [...verifierPins];
  const previousReceiptPins = [...receiptPins];
  const pin = e4bPin as {sourceCommit: string};
  const previousSource = pin.sourceCommit;
  const environment = Object.fromEntries(Object.entries(process.env).filter(([name]) => !name.startsWith('GIT_')));
  environment.GIT_CONFIG_NOSYSTEM = '1';
  environment.GIT_CONFIG_GLOBAL = '/dev/null';
  const git = (...args: string[]) =>
    execFileSync(
      'git',
      [
        '-c',
        'core.hooksPath=/dev/null',
        '-c',
        'user.name=Synthetic Test',
        '-c',
        'user.email=test@example.invalid',
        ...args
      ],
      {
        cwd: dir,
        encoding: 'utf8',
        env: environment
      }
    ).trim();
  const commit = (message: string) => {
    git('add', '.');
    git('commit', '-qm', message);
  };
  try {
    git('init', '-q');
    writeFileSync(
      join(dir, 'package.json'),
      JSON.stringify({
        scripts: {
          'test:quality:release':
            'node --test scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts tests/browser/a.mts'
        }
      })
    );
    commit('synthetic base');
    pin.sourceCommit = git('rev-parse', 'HEAD');
    const verifier = hash(8000);
    verifierPins.splice(0, verifierPins.length, verifier);
    receiptPins.splice(0);
    const proof = shape();
    const receipt = {
      status: 'reviewable-exact-e4b-model-evidence',
      releaseApproved: false,
      modelId: e4bPin.modelId,
      sourceCommit: pin.sourceCommit,
      archive: e4bPin.archive,
      native: e4bPin.native,
      browser: {
        proof,
        verifierSha256: verifier,
        journalSha256: hash(8001),
        metrics: {
          questions: e4bCohort.questions,
          cohort: e4bCohort,
          meetsUpstreamMetricThresholds: true,
          top1Agreement: 0.99,
          meanAbsDp: 0.01
        }
      }
    };
    assert.doesNotThrow(() => assertE4bReceipt(receipt));
    assert.throws(
      () => assertE4bReceipt({...receipt, browser: {...receipt.browser, verifierSha256: hash(8002)}}),
      /Unknown raw/u
    );
    const file = join(dir, e4bEvidencePath);
    mkdirSync(dirname(file), {recursive: true});
    const bytes = Buffer.from(JSON.stringify(receipt));
    writeFileSync(file, bytes);
    commit('synthetic receipt');
    assert.throws(() => checkCommittedE4bReceipt(dir), /No reviewed committed/u);
    receiptPins.push(sha256(bytes));
    assert.equal(checkCommittedE4bReceipt(dir).status, 'committed-e4b-evidence-pin-verified');
    verifierPins.splice(0, 1, hash(8002));
    assert.throws(() => checkCommittedE4bReceipt(dir), /Unknown raw/u);
    verifierPins.splice(0, 1, verifier);
    const altered = Buffer.from(
      JSON.stringify({
        ...receipt,
        browser: {
          ...receipt.browser,
          proof: {
            ...proof,
            remote: {...proof.remote, firstCachedRangeSha256: hash(8003)}
          }
        }
      })
    );
    writeFileSync(file, altered);
    commit('synthetic tamper');
    assert.throws(() => checkCommittedE4bReceipt(dir), /differs from its reviewed digest/u);
    receiptPins.splice(0, 1, sha256(altered));
    assert.throws(() => checkCommittedE4bReceipt(dir), /first cached range/u);
  } finally {
    pin.sourceCommit = previousSource;
    verifierPins.splice(0, verifierPins.length, ...previousVerifierPins);
    receiptPins.splice(0, receiptPins.length, ...previousReceiptPins);
    rmSync(dir, {recursive: true, force: true});
  }
});

test('permits the release test registration and rejects changes to package build inputs', () => {
  const before = {scripts: {'test:quality:release': 'node --test test.mts tests/browser/a.mts', build: 'build'}};
  const after = structuredClone(before);
  after.scripts['test:quality:release'] =
    'node --test test.mts scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts tests/browser/a.mts';
  const git =
    (current: typeof after, artifact = '') =>
    (...args: string[]) => {
      if (args[0] === 'merge-base') return Buffer.alloc(0);
      if (args[0] === 'diff') return Buffer.from(artifact);
      return Buffer.from(JSON.stringify(args[2] === 'HEAD:package.json' ? current : before));
    };
  assert.doesNotThrow(() => assertReleaseTree(git(after)));
  assert.throws(() => assertReleaseTree(git(before)), /must run in release quality CI/u);
  assert.throws(() => assertReleaseTree(git(after, 'packages/web-decision/dist/index.js')), /exact tested package/u);
  assert.throws(
    () => assertReleaseTree(git({scripts: {...after.scripts, build: 'modified'}})),
    /root package build inputs differ/u
  );
});

test('permits one already-registered E4B gate test without weakening the source guard', () => {
  const gate = 'scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts';
  const original = {scripts: {'test:quality:release': `node --test ${gate} tests/browser/a.mts`, build: 'build'}};
  const git =
    (before: typeof original, after: typeof original, artifact = '') =>
    (...args: string[]) => {
      if (args[0] === 'merge-base') return Buffer.alloc(0);
      if (args[0] === 'diff') return Buffer.from(artifact);
      return Buffer.from(JSON.stringify(args[2] === 'HEAD:package.json' ? after : before));
    };
  assert.doesNotThrow(() => assertReleaseTree(git(original, structuredClone(original))));
  const missing = structuredClone(original);
  missing.scripts['test:quality:release'] = 'node --test tests/browser/a.mts';
  assert.throws(() => assertReleaseTree(git(original, missing)), /must run in release quality CI/u);
  const duplicate = structuredClone(original);
  duplicate.scripts['test:quality:release'] += ` ${gate}`;
  assert.throws(() => assertReleaseTree(git(original, duplicate)), /must run in release quality CI/u);
  assert.throws(() => assertReleaseTree(git(duplicate, duplicate)), /exactly once/u);
  const changed = structuredClone(original);
  changed.scripts.build = 'modified';
  assert.throws(() => assertReleaseTree(git(original, changed)), /root package build inputs differ/u);
  assert.throws(
    () => assertReleaseTree(git(original, original, 'packages/web-decision/dist/index.js')),
    /exact tested package/u
  );
});

test('source-only release documentation does not mask a changed package file', () => {
  const script = 'node --test scripts/release/strands-gemma4-v2-e4b-release-evidence.test.mts tests/browser/a.mts';
  const packageJson = {scripts: {'test:quality:release': script, build: 'build'}};
  const git =
    (changes: string[]) =>
    (...args: string[]) => {
      if (args[0] === 'merge-base') return Buffer.alloc(0);
      if (args[0] !== 'diff') return Buffer.from(JSON.stringify(packageJson));
      const paths = args.slice(args.indexOf('--') + 1);
      const covered = changes.filter((change) =>
        paths.some((path) => change === path || change.startsWith(path + '/'))
      );
      return Buffer.from(covered.join('\0'));
    };
  assert.doesNotThrow(() => assertReleaseTree(git(['.github/RELEASING.md'])));
  assert.throws(
    () => assertReleaseTree(git(['.github/RELEASING.md', 'packages/web-decision/src/changed.mts'])),
    /exact tested package/u
  );
});

test('requires original request binding and exact canonical raw E4B JSONL', () => {
  const reference = {request: {state: 'small'}, questions: {q: {codes: ['C', 'D'], probabilities: [0.5, 0.5]}}};
  const original = JSON.stringify(reference);
  const candidate = JSON.stringify({
    line: 0,
    goldenRowSha256: sha256(Buffer.from(original)),
    requestSha256: sha256(Buffer.from(JSON.stringify(reference.request))),
    questions: reference.questions
  });
  assert.doesNotThrow(() => assertE4bRawRow(original, candidate, 0));
  assert.throws(
    () => assertE4bRawRow(original, candidate.replace('{"line":0', '{"line":0,"line":0'), 0),
    /exact producer encoding/u
  );
  assert.throws(() => assertE4bRawRow(original, candidate, 1));
  assert.throws(() => assertE4bRawRow(original, candidate.replace('[0.5,0.5]', '[0.5,0.25]'), 0));
});

test('raw verifier accepts only normal exit, even when failed or timed out child already printed JSON', () => {
  assert.equal(RAW_VERIFIER_TIMEOUT_MS, 30 * 60 * 1000);
  const dir = mkdtempSync(join(tmpdir(), 'e4b-verifier-exit-test-'));
  try {
    const file = join(dir, 'child.mjs');
    const marker = JSON.stringify({synthetic: true});
    const env = {...process.env};
    delete env.NODE_OPTIONS;
    writeFileSync(file, `process.stdout.write(${JSON.stringify(marker)});`);
    assert.equal(executeVerifierProcess(file, [], env, 3000), marker);
    writeFileSync(file, `process.stdout.write(${JSON.stringify(marker)});process.exitCode=4;`);
    assert.throws(
      () => executeVerifierProcess(file, [], env, 3000),
      (error: unknown) => {
        const result = error as {status?: number; stdout?: string};
        return result.status === 4 && result.stdout === marker;
      }
    );
    writeFileSync(file, `process.stdout.write(${JSON.stringify(marker)});setInterval(()=>{},1000);`);
    assert.throws(
      () => executeVerifierProcess(file, [], env, 1500),
      (error: unknown) => {
        const result = error as {code?: string; stdout?: string};
        return result.code === 'ETIMEDOUT' && result.stdout === marker;
      }
    );
  } finally {
    rmSync(dir, {recursive: true});
  }
});

import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readFile, realpath, rm, unlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {readA640Stage, verifyA640BoundData} from './strands-gemma4-v2-a640-persistent-evidence.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';
import {
  checkedInventory,
  checkpointUrl,
  inventorySha256,
  requiredOfflineWeightBytes
} from './strands-gemma4-v2-local-checkpoint.mts';
import {expectedWarmRehash, requiredWarmRanges} from './strands-gemma4-v2-warm-seed.mts';
import {inspectGemma4V2Conformance, GEMMA_V2_OFFICIAL_SUBSET_SHA256} from './strands-gemma4-v2-conformance.mts';
import {validateGemmaV2CpuReferences, GEMMA_V2_CPU_REFERENCE_SHA256} from './strands-gemma4-v2-source-reference.mts';
import {pinnedGemma4V2OfflineAssets} from '../../packages/web-decision/src/strands/gemma4-v2-offline.mts';
import {findGemmaV2ScorerPin, gemmaV2RawProbabilityEncoding} from '../../tests/browser/gemma-v2-raw-capture.mts';
import {gemmaV2ArchiveTokenizerSha256} from '../../tests/browser/gemma-v2-exact-archive-page.mts';
import artifactLock from '../../packages/web-decision/src/catalog/artifacts.lock.json' with {type: 'json'};
import type {ArchiveInfo} from './verify-release-evidence.ts';

// Set WEB_DECISION_A640_INSTALLED_PACKAGE and WEB_DECISION_A640_GOLDEN to the exact historical inputs.
const hash = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const json = (value: unknown) => Buffer.from(JSON.stringify(value));
const modelId = 'strands-decider-e2b-gemma4-v2-2611';
const producerSha256 = 'a'.repeat(64);
const producerDirectory = '/synthetic-e2b-producer';
const baseTime = Date.UTC(2026, 0, 1);
const at = (seconds: number) => new Date(baseTime + seconds * 1000).toISOString();
const floor = 14 * 1024 ** 3;

function playwright(
  title: string,
  attachments: Array<{name: string; contentType: string; body: string}>,
  stdout: string[]
) {
  return json({
    errors: [],
    config: {rootDir: producerDirectory},
    stats: {expected: 1, unexpected: 0, flaky: 0, skipped: 0, startTime: at(0)},
    suites: [
      {
        specs: [
          {
            file: 'persistent.spec.ts',
            title,
            ok: true,
            tests: [
              {
                projectName: 'chromium',
                expectedStatus: 'passed',
                status: 'expected',
                results: [
                  {
                    status: 'passed',
                    retry: 0,
                    duration: 1,
                    errors: [],
                    attachments,
                    stdout: stdout.map((text) => ({text}))
                  }
                ]
              }
            ]
          }
        ]
      }
    ]
  });
}
function attachment(name: string, contentType: string, body: Buffer) {
  return {name, contentType, body: body.toString('base64')};
}
function resources(start: number) {
  return Buffer.from(
    [
      {at: at(start), diskFreeBytes: floor + 9_750_000_000, memoryFreePercent: 25, admission: true},
      {at: at(start + 1), diskFreeBytes: floor + 9_750_000_000, memoryFreePercent: 25, admission: true},
      {at: at(start + 7), diskFreeBytes: floor, memoryFreePercent: 25, admission: false}
    ]
      .map((value) => JSON.stringify(value))
      .join('\n') + '\n'
  );
}
function stage(
  phase: '32k' | 'corpus',
  report: Buffer,
  raw: Buffer,
  inputs: unknown,
  extras: Record<string, Buffer> = {}
) {
  const start = phase === '32k' ? 0 : 20;
  const started = json({status: 'started-not-release-evidence', phase, startedAt: at(start), before: inputs});
  const resource = resources(start);
  const rawName = phase === '32k' ? 'raw-32k.json' : 'raw-rows.jsonl';
  const result = {
    playwrightSha256: hash(report),
    rawSha256: hash(raw),
    ...(phase === '32k'
      ? {onlineSha256: hash(extras['model-online.json']!), localRangesSha256: hash(extras['local-ranges.json']!)}
      : {})
  };
  const complete = json({
    status: 'completed-exact-e2bv2-persistent-stage',
    phase,
    sourceCommit: a640LongIdentity.sourceCommit,
    archiveSha256: a640LongIdentity.archive.sha256,
    releaseApproved: false,
    inputs,
    startedAt: at(start),
    checkedAt: at(start + 8),
    startedSha256: hash(started),
    resourcesSha256: hash(resource),
    result,
    exit: {
      playwrightExitCode: 0,
      signal: null,
      processGroupExited: true,
      startedAt: at(start + 2),
      closedAt: at(start + 6)
    }
  });
  const files: Record<string, Buffer> = {
    'started.json': started,
    'resources.jsonl': resource,
    'playwright.json': report,
    [rawName]: raw,
    'complete.json': complete,
    ...extras
  };
  const hashes = Object.fromEntries(Object.entries(files).map(([name, bytes]) => [name, hash(bytes)]));
  files['verified-process.json'] = json({
    format: 'a640-e2bv2-persistent-worker-exit-0',
    phase,
    producerSha256,
    sourceCommit: a640LongIdentity.sourceCommit,
    archiveSha256: a640LongIdentity.archive.sha256,
    code: 0,
    signal: null,
    workerClosedAt: at(start + 9),
    files: hashes,
    releaseApproved: false
  });
  return files;
}

async function fixture() {
  const installedRoot = process.env.WEB_DECISION_A640_INSTALLED_PACKAGE;
  assert.ok(installedRoot, 'Set WEB_DECISION_A640_INSTALLED_PACKAGE to the exact 0.9.0 installed package.');
  const names = [
    'dist/index.js',
    'dist/strands-gemma4-v2-BOYKNbqD.js',
    'dist/gemma4-v2/graph.wasm',
    'dist/gemma4-v2/local.bin',
    'dist/gemma4-v2/global.bin',
    'dist/gemma4-v2/scoring.bin'
  ];
  const archive: ArchiveInfo = {
    archivePath: 'synthetic',
    archiveSha256: a640LongIdentity.archive.sha256,
    installedRoot,
    packageName: 'web-decision',
    packageVersion: '0.9.0',
    packageTreeSha256: a640LongIdentity.archive.packageTreeSha256,
    bundleSha256: a640LongIdentity.archive.bundleSha256,
    bundlePath: join(installedRoot, 'dist/index.js'),
    installedPackagePathSha256: '',
    entryPathSha256: '',
    archiveFiles: names
  };
  const goldenPath = process.env.WEB_DECISION_A640_GOLDEN;
  assert.ok(goldenPath, 'Set WEB_DECISION_A640_GOLDEN to the pinned upstream golden JSONL.');
  const [cpu, subset, golden] = await Promise.all([
    readFile('tests/fixtures/strands-gemma4-v2-upstream-cpu-reference.json'),
    readFile('tests/fixtures/strands-gemma4-v2-official-subset.json'),
    readFile(goldenPath)
  ]);
  const refs = validateGemmaV2CpuReferences(cpu);
  const scorer = await findGemmaV2ScorerPin(installedRoot, names);
  const served = Object.fromEntries(
    await Promise.all(names.map(async (name) => [name, hash(await readFile(join(installedRoot, name)))]))
  );
  const transport = {served, tokenizerSha256: gemmaV2ArchiveTokenizerSha256, tokenizerServed: true};
  const inventory = await checkedInventory(installedRoot);
  const required = requiredWarmRanges(inventory);
  const needed = new Set(required);
  const [firstOffset, firstBytes, firstHash] = inventory.chunks[0]!;
  const first = {
    url: checkpointUrl,
    host: 'huggingface.co',
    requestRange: `bytes=${firstOffset}-${firstOffset + firstBytes - 1}`,
    contentRange: `bytes ${firstOffset}-${firstOffset + firstBytes - 1}/${inventory.bytes}`,
    status: 206,
    bytes: firstBytes,
    sha256: firstHash,
    observation: 'model-load-range'
  };
  const ranges = inventory.chunks
    .filter(([offset, , digest]) => offset !== firstOffset && needed.has(digest))
    .map(([offset, bytes, digest]) => ({
      requestRange: `bytes=${offset}-${offset + bytes - 1}`,
      contentRange: `bytes ${offset}-${offset + bytes - 1}/${inventory.bytes}`,
      status: 206,
      bytes,
      sha256: digest,
      count: 1
    }));
  const local = {
    mode: 'verified-local-checkpoint-http-range',
    wholeCheckpointOnlineDownloadVerified: false,
    fileSha256: inventory.sha256,
    fileBytes: inventory.bytes,
    inventorySha256,
    ranges,
    requiredRanges: required.length,
    requiredBytes: requiredOfflineWeightBytes,
    localRequiredBytes: requiredOfflineWeightBytes - firstBytes
  };
  const localBytes = json(local);
  const {ranges: _ranges, ...summary} = local;
  const localTransport = {...summary, distinctServedRanges: ranges.length, ledgerSha256: hash(localBytes)};
  const {artifacts: _artifacts, ...staticAssets} = pinnedGemma4V2OfflineAssets([]);
  const onlineStatic = Object.values(staticAssets).map(({base, name, metadata}) => ({
    name,
    url: new URL(name, base).href,
    host: 'huggingface.co',
    status: 200,
    ...metadata
  }));
  const profileIdentity = {dev: 1, ino: 2};
  const browser = {name: 'chromium', version: '158.0.8127.18'};
  const browserCDP = {
    product: 'Chrome/158.0.8127.18',
    protocolVersion: '1.3',
    revision: '@6449d9f9a6a906edff724b7b220199b3fde4615c'
  };
  const host = {device: {model: 'synthetic', isVirtual: false}};
  const hardware = {status: 'Hardware accelerated', renderer: 'synthetic'};
  const adapter = {isFallbackAdapter: false};
  const cacheVerification = {verifiedBytes: 9_693_795_461, verifiedEntries: 9191};
  const initialStorage = {
    mode: 'persistent-chromium-profile',
    origin: 'http://127.0.0.1:44387',
    requiredOfflineWeightBytes,
    before: {quota: 30_000_000_000, usage: 0, overrideActive: false},
    prepared: {readyBefore: false, readyAfter: true, upstreamBytes: requiredOfflineWeightBytes}
  };
  const common = {
    schemaVersion: 1,
    modelId,
    source: 'pinned-upstream',
    sourceCommit: a640LongIdentity.sourceCommit,
    archive: a640LongIdentity.archive,
    catalogSha256: 'synthetic-catalog',
    graphSha256: artifactLock.byModelId[modelId].manifest.files['graph.wasm'].sha256,
    sourceRevision: 'c3c845782095b31d438963ac2afcdfe41b49f757',
    checkpointRevision: 'a5f32ea1bffe2e91c25c0c641d444e8115e28212',
    bundledManifestSha256: artifactLock.byModelId[modelId].manifest.rawSha256,
    cpuFixtureSha256: GEMMA_V2_CPU_REFERENCE_SHA256,
    browser,
    browserCDP,
    hardware,
    adapter,
    host,
    profileIdentity,
    cacheVerification,
    assertions: {
      checkpointRangeObserved: true,
      installedGraphResponseSha256: artifactLock.byModelId[modelId].manifest.files['graph.wasm'].sha256
    }
  };
  const short = refs['text-1024']!;
  const shortResult = {
    model: modelId,
    answers: {[short.questionName]: short.result},
    usage: {input_tokens: short.inputTokens, output_tokens: short.outputTokens}
  };
  const online = {
    sourceUrl: checkpointUrl,
    firstObservedRange: first,
    onlineStatic,
    observation: 'model-load-range',
    wholeCheckpointOnlineDownloadVerified: false,
    short: shortResult,
    shortRequestSha256: short.requestSha256,
    archive: a640LongIdentity.archive,
    sourceCommit: a640LongIdentity.sourceCommit,
    profileIdentity,
    releaseApproved: false
  };
  const image = refs['image-single']!;
  const onlineImage = {
    model: modelId,
    answers: {[image.questionName]: image.result},
    usage: {input_tokens: image.inputTokens, output_tokens: image.outputTokens}
  };
  const longRef = JSON.parse(JSON.parse(cpu.toString()).cases['text-32768'].resultJson);
  const actual = {...longRef, model: modelId};
  const rawLongObject = {
    ...common,
    rehash: {mode: 'online-prepareOffline-after-short-inference'},
    storage: initialStorage,
    archiveSha256: a640LongIdentity.archive.sha256,
    bundleSha256: a640LongIdentity.archive.bundleSha256,
    packageVersion: '0.9.0',
    requestSha256: refs['text-32768']!.requestSha256,
    referenceSha256: '698422709834f58bea9e96d72a191391899b5c4b72d75cf141f8826671053991',
    reference: longRef,
    actual,
    elapsedMs: 1,
    transport,
    scorer,
    sourceUrl: checkpointUrl,
    firstObservedRange: first,
    onlineStatic,
    observation: 'model-load-range',
    wholeCheckpointOnlineDownloadVerified: false,
    localTransport,
    releaseApproved: false
  };
  const inputs = {synthetic: true};
  const buildLong = (observation: Record<string, unknown>, onlineData: Record<string, unknown>) => {
    const raw = json(observation);
    const data = {
      ...observation,
      onlineImage,
      onlineImageRequestSha256: image.requestSha256,
      raw32kSha256: hash(raw),
      cleanup: 'passed'
    };
    const report = playwright(
      'a640 persistent Chromium captures the pinned 32768-token reference',
      [attachment('a640-e2bv2-persistent-32k.json', 'application/json', json(data))],
      [
        'INSTALLED_REFERENCE_RAW ' + JSON.stringify(observation) + '\n',
        'INSTALLED_REFERENCE ' + JSON.stringify({...observation, maxDelta: 0, tolerance: null}) + '\n'
      ]
    );
    return stage('32k', report, raw, inputs, {'model-online.json': json(onlineData), 'local-ranges.json': localBytes});
  };
  const longFiles = buildLong(rawLongObject, online);
  const goldLines = golden.toString().trimEnd().split('\n');
  const rows = (JSON.parse(subset.toString()) as {rows: number[]}).rows.map((line) => {
    const row = JSON.parse(goldLines[line]!);
    return {
      line,
      questions: Object.fromEntries(
        Object.entries(row.questions as Record<string, {codes: string[]; probabilities: number[]}>).map(([name, q]) => [
          name,
          {codes: q.codes, probabilities: q.probabilities.map(Math.fround)}
        ])
      )
    };
  });
  const vectors = Buffer.from(rows.map((row) => JSON.stringify(row)).join('\n') + '\n');
  const metrics = inspectGemma4V2Conformance(
    golden,
    vectors,
    {bytes: subset, sha256: GEMMA_V2_OFFICIAL_SUBSET_SHA256},
    'raw-fp32'
  );
  const cases = Object.fromEntries(
    ['text-1024', 'image-single', 'image-multiple', 'noul', 'score'].map((name) => {
      const r = refs[name]!;
      return [
        name,
        {
          requestSha256: r.requestSha256,
          inputTokens: r.inputTokens,
          outputTokens: r.outputTokens,
          imageCount: r.imageCount,
          result: r.result
        }
      ];
    })
  );
  const corpus = {
    ...common,
    rehash: expectedWarmRehash(inventory),
    storage: {...initialStorage, prepared: {readyBefore: true, readyAfter: true, upstreamBytes: 0}},
    caseMode: 'five-cases-external-32k-required',
    cases,
    checkpointTransport: {
      mode: 'verified-local-checkpoint-with-separate-pinned-public-range',
      sourceUrl: checkpointUrl,
      firstObservedRange: first,
      onlineStatic,
      localTransport,
      wholeCheckpointOnlineDownloadVerified: false,
      observation: 'preceding-exact-owned-32k',
      longReceipt: hash(longFiles['verified-process.json']!)
    },
    offline: {cacheStatus: 'complete', blockedRequests: [], browserRestarted: true, result: image.result},
    recovery: 'passed',
    conformance: {probabilityEncoding: gemmaV2RawProbabilityEncoding, ...metrics},
    rawCapture: {...scorer, breakpointColumn: scorer.columnNumber, frames: 1066, ...transport},
    offlineBootstrap: {
      served: {'dist/index.js': served['dist/index.js'], [scorer.path]: served[scorer.path]},
      tokenizerSha256: gemmaV2ArchiveTokenizerSha256,
      tokenizerServed: true
    },
    rawVectorsSha256: hash(vectors),
    releaseApproved: false,
    cleanup: 'passed'
  };
  const buildCorpus = (data: typeof corpus, body: Buffer) =>
    stage(
      'corpus',
      playwright(
        'a640 persistent Chromium records five cases and the official FP32 cohort',
        [
          attachment('gemma-v2-public-code-probabilities.jsonl', 'application/x-ndjson', body),
          attachment('gemma-v2-public-run.json', 'application/json', json(data))
        ],
        []
      ),
      body,
      inputs
    );
  const corpusFiles = buildCorpus(corpus, vectors);
  return {
    longFiles,
    corpusFiles,
    producerSha256,
    producerDirectory,
    inputs,
    archive,
    cpu,
    subset,
    golden,
    catalogSha256: 'synthetic-catalog',
    corpus,
    vectors,
    buildCorpus,
    buildLong,
    rawLongObject,
    online
  };
}

test('synthetic bound coordinator validates all 360 requests and rejects targeted tampering', async () => {
  const x = await fixture();
  const result = await verifyA640BoundData(x);
  assert.equal(result.metrics.selectedRows, 360);
  assert.equal(result.metrics.questions, 1066);
  assert.equal(result.metrics.meetsUpstreamMetricThresholds, true);
  const forged = {
    ...x.corpus.offlineBootstrap,
    served: {...x.corpus.offlineBootstrap.served, 'dist/index.js': 'f'.repeat(64)}
  };
  await assert.rejects(
    verifyA640BoundData({...x, corpusFiles: x.buildCorpus({...x.corpus, offlineBootstrap: forged}, x.vectors)})
  );
  const rows = x.vectors.toString().trimEnd().split('\n');
  rows.pop();
  const missing = Buffer.from(rows.join('\n') + '\n');
  await assert.rejects(
    verifyA640BoundData({...x, corpusFiles: x.buildCorpus({...x.corpus, rawVectorsSha256: hash(missing)}, missing)})
  );
  const failed = {
    ...x.longFiles,
    'verified-process.json': json({...JSON.parse(x.longFiles['verified-process.json']!.toString()), code: 1})
  };
  await assert.rejects(verifyA640BoundData({...x, longFiles: failed}));
  const alteredLong = {
    ...x.rawLongObject,
    actual: {...x.rawLongObject.actual, usage: {input_tokens: 1, output_tokens: 1}}
  };
  await assert.rejects(verifyA640BoundData({...x, longFiles: x.buildLong(alteredLong, x.online)}));
  const falseFirst = {...x.online.firstObservedRange, sha256: 'f'.repeat(64)};
  const forgedLong = x.buildLong(
    {...x.rawLongObject, firstObservedRange: falseFirst},
    {...x.online, firstObservedRange: falseFirst}
  );
  const forgedCorpus = {
    ...x.corpus,
    checkpointTransport: {
      ...x.corpus.checkpointTransport,
      firstObservedRange: falseFirst,
      longReceipt: hash(forgedLong['verified-process.json']!)
    }
  };
  await assert.rejects(
    verifyA640BoundData({...x, longFiles: forgedLong, corpusFiles: x.buildCorpus(forgedCorpus, x.vectors)})
  );
  const tmp = await realpath(await mkdtemp(join(tmpdir(), 'SYNTHETIC-a640-e2e-')));
  try {
    const long = join(tmp, '32k'),
      corpus = join(tmp, 'corpus');
    await mkdir(long);
    await mkdir(corpus);
    for (const [directory, files] of [
      [long, x.longFiles],
      [corpus, x.corpusFiles]
    ] as const)
      for (const [name, data] of Object.entries(files))
        await writeFile(join(directory, name), data, {flag: 'wx', mode: 0o600});
    const longStage = await readA640Stage(long, '32k', producerSha256, x.inputs);
    const corpusStage = await readA640Stage(corpus, 'corpus', producerSha256, x.inputs);
    assert.equal(
      (await verifyA640BoundData({...x, longFiles: longStage.files, corpusFiles: corpusStage.files})).metrics.questions,
      1066
    );
    await writeFile(join(corpus, 'failed.json'), 'synthetic failure', {flag: 'wx'});
    await assert.rejects(readA640Stage(corpus, 'corpus', producerSha256, x.inputs));
    await unlink(join(corpus, 'failed.json'));
    await unlink(join(corpus, 'raw-rows.jsonl'));
    await assert.rejects(readA640Stage(corpus, 'corpus', producerSha256, x.inputs));
  } finally {
    await rm(tmp, {recursive: true, force: true});
  }
});

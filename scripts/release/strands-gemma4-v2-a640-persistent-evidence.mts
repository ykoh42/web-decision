import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {constants} from 'node:fs';
import {lstat, open, realpath} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import artifactLock from '../../packages/web-decision/src/catalog/artifacts.lock.json' with {type: 'json'};
import {archiveIdentity, cleanSourceCommit, record} from './curated-gpu-evidence.mts';
import {collectReleaseEvidenceInputs, type ArchiveInfo} from './verify-release-evidence.ts';
import {verifyA640LongRecord, verifyOnlineShort} from './strands-gemma4-v2-a640-long-record.mts';
import {verifyA640OfflineBootstrap} from './strands-gemma4-v2-a640-bootstrap.mts';
import {a640LongIdentity} from './strands-gemma4-v2-a640-long-policy.mts';
import {assertSplitVerifierSource} from './strands-gemma4-v2-split-source.mts';
import {assertPersistentStageBindings} from './strands-gemma4-v2-a640-stage-binding.mts';
import {assertA640Transport} from './strands-gemma4-v2-a640-transport.mts';
import {verifyA640Resources} from './strands-gemma4-v2-a640-resources.mts';
import {
  assertCanonicalRawVectors,
  assertCohortMetrics,
  assertCohortOperational,
  assertMatchingGpu,
  passingChromiumRun,
  stdoutRecord,
  verifySplitNativeBuild
} from './strands-gemma4-v2-split-evidence.mts';
import {assertGemma4V2ReleaseRecord, assertGemmaV2RawCapture} from './strands-gemma4-v2-release-evidence.mts';
import {
  GEMMA_V2_CPU_REFERENCE_PATH,
  GEMMA_V2_CPU_REFERENCE_SHA256,
  validateGemmaV2CpuReferences
} from './strands-gemma4-v2-source-reference.mts';
import {
  GEMMA_V2_OFFICIAL_GOLDEN_SHA256,
  GEMMA_V2_OFFICIAL_SUBSET_PATH,
  GEMMA_V2_OFFICIAL_SUBSET_SHA256,
  inspectGemma4V2Conformance
} from './strands-gemma4-v2-conformance.mts';
import {checkedInventory, verifyCheckpointFile} from './strands-gemma4-v2-local-checkpoint.mts';
import {expectedWarmRehash, requiredWarmRanges} from './strands-gemma4-v2-warm-seed.mts';
import {pinnedGemma4V2OfflineAssets} from '../../packages/web-decision/src/strands/gemma4-v2-offline.mts';
import {findGemmaV2ScorerPin} from '../../tests/browser/gemma-v2-raw-capture.mts';
import {readGemmaV2PublicGoldenRequests} from '../../tests/browser/gemma-v2-public-evidence.mts';

// Only include independently reviewed producer manifests.
// The local OS, Node, tsx, Playwright and Chromium binaries remain trusted runtime dependencies.
const reviewedProducerManifests: readonly string[] = [
  'bf0d4d2bf073d7d24c9b4e9a70955a6f2571c5fe81dac9e926b095d91daf7046'
];
const modelId = 'strands-decider-e2b-gemma4-v2-2611';
const verifierRoot = fileURLToPath(new URL('../../', import.meta.url));
const longTitle = 'a640 persistent Chromium captures the pinned 32768-token reference';
const corpusTitle = 'a640 persistent Chromium records five cases and the official FP32 cohort';
const sha = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const parse = (bytes: Uint8Array) => record(JSON.parse(Buffer.from(bytes).toString('utf8')), 'Invalid evidence JSON');

async function regular(path: string) {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const before = await file.stat({bigint: true});
    assert.ok(
      before.isFile() && before.nlink === 1n && before.size > 0n && before.size <= 64n * 1024n ** 2n,
      `Invalid evidence file: ${path}`
    );
    if (process.getuid) assert.equal(before.uid, BigInt(process.getuid()));
    const bytes = await file.readFile();
    const after = await file.stat({bigint: true});
    assert.equal(BigInt(bytes.length), before.size);
    assert.deepEqual(
      [after.dev, after.ino, after.size, after.mtimeNs, after.ctimeNs],
      [before.dev, before.ino, before.size, before.mtimeNs, before.ctimeNs],
      `Evidence changed while reading: ${path}`
    );
    return bytes;
  } finally {
    await file.close();
  }
}

function inline(run: Record<string, unknown>, name: string, type: string, count: number) {
  assert.ok(Array.isArray(run.attachments) && run.attachments.length === count);
  const items = run.attachments.filter((item) => record(item, 'Invalid attachment').name === name);
  assert.equal(items.length, 1);
  const item = record(items[0], 'Missing attachment');
  assert.equal(item.contentType, type);
  assert.equal(item.path, undefined);
  assert.ok(typeof item.body === 'string' && item.body.length > 0);
  const bytes = Buffer.from(item.body, 'base64');
  assert.equal(bytes.toString('base64'), item.body);
  return bytes;
}

async function producerManifest(path: string) {
  assert.equal(await realpath(path), resolve(path));
  const bytes = await regular(path);
  const digest = sha(bytes);
  assert.ok(reviewedProducerManifests.includes(digest), 'No reviewed a640 persistent producer closure is pinned.');
  const manifest = parse(bytes);
  assert.ok(Object.keys(manifest).length > 0);
  for (const [file, hash] of Object.entries(manifest)) {
    assert.ok(typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash));
    const resolved = file.startsWith('/') ? resolve(file) : resolve(dirname(path), file);
    if (!file.startsWith('/')) assert.ok(!file.includes('/') && file !== '.' && file !== '..');
    assert.equal(await realpath(resolved), resolved);
    assert.equal(sha(await regular(resolved)), hash, `Producer closure differs: ${file}`);
  }
  return {digest, directory: dirname(path), bytes};
}

export async function readA640Stage(
  directory: string,
  phase: '32k' | 'corpus',
  producerSha256: string,
  inputs: unknown
) {
  assert.equal(await realpath(directory), resolve(directory));
  await assert.rejects(lstat(join(directory, 'failed.json')), {code: 'ENOENT'});
  const raw = phase === '32k' ? 'raw-32k.json' : 'raw-rows.jsonl';
  const names = [
    'complete.json',
    'playwright.json',
    'started.json',
    'resources.jsonl',
    raw,
    'verified-process.json',
    ...(phase === '32k' ? ['model-online.json', 'local-ranges.json'] : [])
  ];
  const files = Object.fromEntries(
    await Promise.all(names.map(async (name) => [name, await regular(join(directory, name))]))
  );
  const binding = assertPersistentStageBindings({phase, files, producerSha256, inputs});
  verifyA640Resources(files['resources.jsonl']!, binding.completed);
  return {files, binding};
}

/** Recompute bound raw evidence; callers must independently establish package and producer trust. */
export async function verifyA640BoundData(options: {
  longFiles: Record<string, Buffer>;
  corpusFiles: Record<string, Buffer>;
  producerSha256: string;
  producerDirectory: string;
  inputs: unknown;
  archive: ArchiveInfo;
  cpu: Buffer;
  subset: Buffer;
  golden: Buffer;
  catalogSha256: string;
}) {
  const {
    longFiles,
    corpusFiles,
    producerSha256,
    producerDirectory,
    inputs,
    archive,
    cpu,
    subset,
    golden,
    catalogSha256
  } = options;
  const longStage = {
    files: longFiles,
    binding: assertPersistentStageBindings({phase: '32k', files: longFiles, producerSha256, inputs})
  };
  const corpusStage = {
    files: corpusFiles,
    binding: assertPersistentStageBindings({phase: 'corpus', files: corpusFiles, producerSha256, inputs})
  };
  verifyA640Resources(longFiles['resources.jsonl']!, longStage.binding.completed);
  verifyA640Resources(corpusFiles['resources.jsonl']!, corpusStage.binding.completed);
  const refs = validateGemmaV2CpuReferences(cpu);
  const scorer = await findGemmaV2ScorerPin(archive.installedRoot, archive.archiveFiles);
  assert.ok(
    Date.parse(String(longStage.binding.process.workerClosedAt)) <=
      Date.parse(String(corpusStage.binding.started.startedAt)),
    'The 32K process must finish before the corpus starts.'
  );
  const longRun = passingChromiumRun(
    longStage.files['playwright.json']!,
    producerDirectory,
    'persistent.spec.ts',
    longTitle
  );
  const longData = parse(inline(longRun, 'a640-e2bv2-persistent-32k.json', 'application/json', 1));
  assert.equal(longData.catalogSha256, catalogSha256);
  assert.equal(longData.bundledManifestSha256, artifactLock.byModelId[modelId].manifest.rawSha256);
  assert.equal(longData.cpuFixtureSha256, GEMMA_V2_CPU_REFERENCE_SHA256);
  assert.equal(longData.graphSha256, artifactLock.byModelId[modelId].manifest.files['graph.wasm'].sha256);
  const rawLong = longStage.files['raw-32k.json']!;
  assert.deepEqual(stdoutRecord(longRun, 'INSTALLED_REFERENCE_RAW'), parse(rawLong));
  const long = await verifyA640LongRecord(longData, rawLong, archive, cpu);
  const summary = stdoutRecord(longRun, 'INSTALLED_REFERENCE');
  assert.equal(summary.tolerance, null);
  assert.equal(summary.maxDelta, long.maxDelta);
  for (const [key, value] of Object.entries(parse(rawLong))) assert.deepEqual(summary[key], value);
  const corpusRun = passingChromiumRun(
    corpusStage.files['playwright.json']!,
    producerDirectory,
    'persistent.spec.ts',
    corpusTitle
  );
  const corpus = parse(inline(corpusRun, 'gemma-v2-public-run.json', 'application/json', 2));
  assert.equal(corpus.caseMode, 'five-cases-external-32k-required');
  assert.equal(corpus.releaseApproved, false);
  assert.equal(corpus.sourceCommit, a640LongIdentity.sourceCommit);
  assert.equal(corpus.sourceRevision, 'c3c845782095b31d438963ac2afcdfe41b49f757');
  assert.equal(corpus.checkpointRevision, 'a5f32ea1bffe2e91c25c0c641d444e8115e28212');
  assert.equal(corpus.catalogSha256, catalogSha256);
  assert.equal(corpus.bundledManifestSha256, artifactLock.byModelId[modelId].manifest.rawSha256);
  assert.equal(corpus.cpuFixtureSha256, GEMMA_V2_CPU_REFERENCE_SHA256);
  assert.equal(corpus.graphSha256, artifactLock.byModelId[modelId].manifest.files['graph.wasm'].sha256);
  const vectors = inline(corpusRun, 'gemma-v2-public-code-probabilities.jsonl', 'application/x-ndjson', 2);
  assert.deepEqual(vectors, corpusStage.files['raw-rows.jsonl']);
  assert.equal(corpus.rawVectorsSha256, sha(vectors));
  assertCanonicalRawVectors(vectors);
  const metrics = inspectGemma4V2Conformance(
    golden,
    vectors,
    {bytes: subset, sha256: GEMMA_V2_OFFICIAL_SUBSET_SHA256},
    'raw-fp32'
  );
  assert.deepEqual([metrics.selectedRows, metrics.questions], [360, 1066]);
  assertCohortMetrics(corpus.conformance, metrics);
  await assertGemmaV2RawCapture(corpus, archive, metrics.questions);
  await verifyA640OfflineBootstrap(corpus.offlineBootstrap, archive, scorer.path);
  const capture = record(corpus.rawCapture, 'Missing corpus raw capture');
  const priorTransport = record(longData.transport, 'Missing original 32K asset responses');
  assert.deepEqual(capture.served, priorTransport.served, 'Corpus cold-response attribution differs.');
  assert.equal(capture.tokenizerSha256, priorTransport.tokenizerSha256);
  assert.equal(capture.tokenizerServed, priorTransport.tokenizerServed);
  assertCohortOperational(corpus);
  assertMatchingGpu(corpus, long);
  const cases = record(corpus.cases, 'Missing corpus cases');
  assert.deepEqual(Object.keys(cases).sort(), ['image-multiple', 'image-single', 'noul', 'score', 'text-1024']);
  const differences = assertGemma4V2ReleaseRecord({...corpus, cases: {...cases, 'text-32768': long.sample}}, archive, {
    status: 'pinned-upstream-cpu',
    cases: refs
  });
  const image = record(longData.onlineImage, 'Missing online image inference');
  assert.equal(longData.onlineImageRequestSha256, refs['image-single']!.requestSha256);
  assert.deepEqual(
    record(
      record(image.answers, 'Missing online image answers')[refs['image-single']!.questionName],
      'Missing image answer'
    ),
    record(cases['image-single'], 'Missing corpus image').result
  );
  const online = parse(longStage.files['model-online.json']!);
  const short = verifyOnlineShort(online, cpu);
  const inventory = await checkedInventory(archive.installedRoot);
  const {artifacts: _artifacts, ...staticAssets} = pinnedGemma4V2OfflineAssets([]);
  const staticPins = Object.values(staticAssets).map(({base, name, metadata}) => ({
    url: new URL(name, base).href,
    name,
    ...metadata
  }));
  assertA640Transport({
    long: longData,
    corpus,
    online,
    localBytes: longStage.files['local-ranges.json']!,
    inventory,
    requiredDigests: requiredWarmRanges(inventory),
    staticPins,
    longProcessSha256: sha(longStage.files['verified-process.json']!),
    expectedOfflineRehash: expectedWarmRehash(inventory)
  });
  return {long, short, metrics, differences, inventory};
}

export async function verifyA640PersistentEvidence(args: {
  source: string;
  archive: string;
  installed: string;
  golden: string;
  nativeEvidence: string;
  producerManifest: string;
  longDirectory: string;
  corpusDirectory: string;
  checkpoint: string;
}) {
  const producer = await producerManifest(args.producerManifest);
  const verifierCommit = cleanSourceCommit(verifierRoot);
  const sourceVerification = assertSplitVerifierSource(verifierRoot, a640LongIdentity.sourceCommit, verifierCommit);
  assert.equal(await realpath(args.source), resolve(args.source));
  assert.equal(cleanSourceCommit(args.source), a640LongIdentity.sourceCommit);
  const {archive, models, catalogSha256} = await collectReleaseEvidenceInputs({
    archivePath: args.archive,
    installedPackagePath: args.installed
  });
  assert.deepEqual(archiveIdentity(archive), a640LongIdentity.archive);
  assert.equal(models.length, 6);
  assert.ok(models.some((model) => model.modelId === modelId));
  const [cpu, subset, golden] = await Promise.all([
    regular(join(args.source, GEMMA_V2_CPU_REFERENCE_PATH)),
    regular(join(args.source, GEMMA_V2_OFFICIAL_SUBSET_PATH)),
    regular(args.golden)
  ]);
  assert.equal(sha(cpu), GEMMA_V2_CPU_REFERENCE_SHA256);
  assert.equal(sha(subset), GEMMA_V2_OFFICIAL_SUBSET_SHA256);
  assert.equal(sha(golden), GEMMA_V2_OFFICIAL_GOLDEN_SHA256);
  const refs = validateGemmaV2CpuReferences(cpu);
  assert.equal(Object.keys(refs).length, 6);
  assert.equal(readGemmaV2PublicGoldenRequests(golden, subset).length, 360);
  const scorer = await findGemmaV2ScorerPin(archive.installedRoot, archive.archiveFiles);
  assert.equal(scorer.sha256, '8085064019fd3c3a3fc2afd3c429a4ed9487d8f7cb7d6315e84e266be3a28058');
  const native = await verifySplitNativeBuild(args.nativeEvidence, archive.installedRoot);
  const inputs = {
    sourceCommit: a640LongIdentity.sourceCommit,
    archive: archiveIdentity(archive),
    catalogSha256,
    scorer,
    native,
    referenceCases: Object.keys(refs),
    goldenSha256: GEMMA_V2_OFFICIAL_GOLDEN_SHA256,
    goldenRows: 360,
    officialQuestions: 1066
  };
  const [longStage, corpusStage] = await Promise.all([
    readA640Stage(args.longDirectory, '32k', producer.digest, inputs),
    readA640Stage(args.corpusDirectory, 'corpus', producer.digest, inputs)
  ]);
  const {long, short, metrics, differences, inventory} = await verifyA640BoundData({
    longFiles: longStage.files,
    corpusFiles: corpusStage.files,
    producerSha256: producer.digest,
    producerDirectory: producer.directory,
    inputs,
    archive,
    cpu,
    subset,
    golden,
    catalogSha256
  });
  const checkpoint = await open(args.checkpoint, 'r');
  try {
    await verifyCheckpointFile(checkpoint, inventory);
  } finally {
    await checkpoint.close();
  }
  for (const [directory, phase, snapshot] of [
    [args.longDirectory, '32k', longStage],
    [args.corpusDirectory, 'corpus', corpusStage]
  ] as const)
    assert.deepEqual(
      (await readA640Stage(directory, phase, producer.digest, inputs)).files,
      snapshot.files,
      'Original stage changed during verification.'
    );
  assert.deepEqual(
    await producerManifest(args.producerManifest),
    producer,
    'Producer closure changed during verification.'
  );
  assert.equal(cleanSourceCommit(args.source), a640LongIdentity.sourceCommit);
  assert.deepEqual(
    archiveIdentity(
      (await collectReleaseEvidenceInputs({archivePath: args.archive, installedPackagePath: args.installed})).archive
    ),
    a640LongIdentity.archive
  );
  return {
    status: 'verified-a640-e2bv2-persistent-split',
    releaseApproved: false,
    archive: a640LongIdentity.archive,
    verifierCommit,
    sourceVerification,
    transport:
      'one actual model-load HF range and six static assets; remaining checkpoint verified local; warm offline corpus',
    wholeCheckpointOnlineDownloadVerified: false,
    producerSha256: producer.digest,
    long: longStage.binding.hashes,
    corpus: corpusStage.binding.hashes,
    short,
    longMaxDelta: long.maxDelta,
    metrics,
    differences,
    native
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [
    source,
    archive,
    installed,
    golden,
    nativeEvidence,
    producerManifestPath,
    longDirectory,
    corpusDirectory,
    checkpoint
  ] = process.argv.slice(2);
  assert.ok(
    source &&
      archive &&
      installed &&
      golden &&
      nativeEvidence &&
      producerManifestPath &&
      longDirectory &&
      corpusDirectory &&
      checkpoint
  );
  console.log(
    JSON.stringify(
      await verifyA640PersistentEvidence({
        source,
        archive,
        installed,
        golden,
        nativeEvidence,
        producerManifest: producerManifestPath,
        longDirectory,
        corpusDirectory,
        checkpoint
      }),
      null,
      2
    )
  );
}

import {readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, test, type Page} from '@playwright/test';
import {E4B_V1_STATIC} from '../../packages/web-decision/src/strands/gemma4-v1-e4b-assets.mjs';
import {archiveIdentity, cleanSourceCommit, sha256} from '../../scripts/release/curated-gpu-evidence.mjs';
import {verifyArchiveInstall} from '../../scripts/release/verify-release-evidence.ts';
import {routeGemmaExactArchive, verifyGemmaArchiveResources} from './gemma-v2-exact-archive-page.mjs';
import {readE4BV1Inventory} from './gemma-v1-e4b-local-checkpoints.mjs';
import {remoteCheckpointTarget, verifyRemoteObservation, type RemoteTarget} from './gemma-v1-e4b-remote-evidence.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const modelId = 'strands-decider-e4b-gemma4-v1-2610';
const base =
  'https://huggingface.co/StrandsAgents/strands-decider-E4B-gemma4-v1-2610/resolve/1344d44397c457f3be34b8ff15c593b41248c6bf/';

function required(name: string) {
  const value = process.env[name];
  if (!value) throw new Error(`Missing ${name}.`);
  return value;
}

async function fetchTarget(page: Page, target: RemoteTarget) {
  const responsePromise = page.waitForResponse(
    (response) => {
      let request = response.request();
      while (request.redirectedFrom()) request = request.redirectedFrom()!;
      return request.url() === target.url && (response.status() < 300 || response.status() >= 400);
    },
    {timeout: 10 * 60_000}
  );
  const observedPromise = page.evaluate(async (input) => {
    const headers = input.range
      ? {Range: `bytes=${input.range.offset}-${input.range.offset + input.bytes - 1}`}
      : undefined;
    const response = await fetch(input.url, {...(headers ? {headers} : {}), cache: 'no-store', credentials: 'omit'});
    const bytes = await response.arrayBuffer();
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return {
      role: input.role,
      requestedUrl: input.url,
      finalHost: new URL(response.url).hostname,
      status: response.status,
      bytes: bytes.byteLength,
      sha256: [...new Uint8Array(hash)].map((value) => value.toString(16).padStart(2, '0')).join(''),
      contentRange: response.headers.get('content-range'),
      contentLength: response.headers.get('content-length')
    };
  }, target);
  const [observed, actualResponse] = await Promise.all([observedPromise, responsePromise]);
  expect(actualResponse.fromServiceWorker()).toBe(false);
  expect(new URL(actualResponse.url()).hostname).toBe(observed.finalHost);
  return verifyRemoteObservation(target, observed);
}

test.use({serviceWorkers: 'block'});
test('checks direct browser delivery of the E4B v1 checkpoint prefixes and tokenizer', async ({
  page,
  baseURL
}, info) => {
  test.skip(process.env.WEB_DECISION_E4BV1_DIRECT_REMOTE !== '1', 'Enable direct remote browser verification.');
  test.setTimeout(45 * 60_000);
  if (!baseURL) throw new Error('A local application origin is required.');
  const archivePath = resolve(required('WEB_DECISION_E4BV1_ARCHIVE'));
  const installedPath = resolve(required('WEB_DECISION_E4BV1_INSTALLED'));
  const receiptPath = resolve(required('WEB_DECISION_E4BV1_REMOTE_RECEIPT'));
  const expectedSha = required('WEB_DECISION_E4BV1_ARCHIVE_SHA256');
  expect(expectedSha).toMatch(/^[a-f0-9]{64}$/u);
  const commit = cleanSourceCommit(root);
  const archive = await verifyArchiveInstall(archivePath, installedPath);
  expect(archive.archiveSha256).toBe(expectedSha);
  const inventories = await Promise.all(
    (['base', 'adapter', 'head'] as const).map(async (role) =>
      readE4BV1Inventory(
        role,
        await readFile(join(archive.installedRoot, 'assets/strands-gemma4-v1-e4b', `${role}.inventory.json`))
      )
    )
  );
  const targets: RemoteTarget[] = [
    ...inventories.map((inventory, index) => remoteCheckpointTarget(['base', 'adapter', 'head'][index]!, inventory)),
    {role: 'tokenizer', url: base + 'tokenizer.json', ...E4B_V1_STATIC.tokenizer},
    {role: 'tokenizerConfig', url: base + 'tokenizer_config.json', ...E4B_V1_STATIC.tokenizerConfig}
  ];
  const exact = await routeGemmaExactArchive(page.context(), baseURL, archive.installedRoot, archive.archiveFiles);
  await page.goto(exact.url());
  const browser = await page.evaluate(() => navigator.userAgent);
  const observations = [];
  for (const target of targets) {
    console.log(`E4BV1_REMOTE_START ${target.role}`);
    observations.push(await fetchTarget(page, target));
    console.log(`E4BV1_REMOTE_DONE ${target.role}`);
  }
  const served = exact.evidence();
  await verifyGemmaArchiveResources(archive.installedRoot, archive.archiveFiles, served.served, ['dist/index.js']);
  expect(cleanSourceCommit(root)).toBe(commit);
  const finalArchive = await verifyArchiveInstall(archivePath, installedPath);
  expect(archiveIdentity(finalArchive)).toEqual(archiveIdentity(archive));
  const receipt = {
    status: 'completed-direct-remote-prefixes-and-tokenizer',
    releaseApproved: false,
    sourceCommit: commit,
    producerSha256: sha256(await readFile(fileURLToPath(import.meta.url))),
    archive: archiveIdentity(archive),
    modelId,
    browser,
    observations,
    served,
    wholeCheckpointOnlineDownloadVerified: false,
    scope:
      'Direct browser fetch verified one pinned range of each checkpoint and the complete tokenizer files. It does not establish full remote checkpoint delivery or package-model inference.'
  };
  await writeFile(receiptPath, JSON.stringify(receipt, null, 2) + '\n', {flag: 'wx'});
  await info.attach('e4b-v1-direct-remote.json', {
    contentType: 'application/json',
    body: Buffer.from(JSON.stringify(receipt))
  });
  console.log(`E4BV1_REMOTE_RECEIPT ${receiptPath}`);
});

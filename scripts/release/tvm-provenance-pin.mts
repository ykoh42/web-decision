import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {isAbsolute, resolve, sep} from 'node:path';
import {MODEL_PROVENANCE_MANIFEST_SHA256} from '../ci/model-provenance.ts';
import {e4bPin} from './strands-gemma4-v2-e4b-policy.mjs';

type RecordValue = Record<string, unknown>;
type Toolchain = {tvmVersion: string; tvmSourceRevision: string};
function record(value: unknown, label: string): RecordValue {
  assert.ok(value && typeof value === 'object' && !Array.isArray(value), label);
  return value as RecordValue;
}
function pin(version: unknown, revision: unknown): Toolchain {
  assert.ok(
    typeof version === 'string' && /^\d+\.\d+\.\d+(?:\.post\d+)?$/u.test(version),
    'Missing pinned TVM version.'
  );
  assert.ok(typeof revision === 'string' && /^[a-f0-9]{40}$/u.test(revision), 'Missing pinned TVM source revision.');
  return {tvmVersion: version, tvmSourceRevision: revision};
}
async function pinnedJson(root: string, ref: unknown): Promise<RecordValue> {
  const item = record(ref, 'Missing pinned provenance reference.');
  assert.ok(typeof item.path === 'string' && item.path && !isAbsolute(item.path));
  assert.match(typeof item.sha256 === 'string' ? item.sha256 : '', /^[a-f0-9]{64}$/u);
  const base = resolve(root),
    path = resolve(base, item.path);
  assert.ok(path.startsWith(base + sep), 'Provenance path escapes its root.');
  const bytes = await readFile(path);
  assert.equal(
    createHash('sha256').update(bytes).digest('hex'),
    item.sha256,
    'Provenance bytes differ from their pin.'
  );
  return record(JSON.parse(bytes.toString('utf8')), 'Invalid pinned provenance JSON.');
}
function nestedTvm(data: RecordValue, field: 'tvm' | 'toolchain'): Toolchain {
  const tvm = record(
    field === 'tvm' ? data.tvm : record(data.toolchain, 'Missing toolchain.').tvm,
    'Missing TVM toolchain.'
  );
  const patches = field === 'tvm' ? tvm.sourceChanges : tvm.sourcePatches;
  assert.deepEqual(patches, [], 'Pinned TVM conversion source changes are not empty.');
  return pin(tvm.version, tvm.revision);
}
function nativeTvm(report: RecordValue): Toolchain {
  const env = record(report.buildEnvironment, 'Missing native build environment.');
  const native = record(env.nativeTvm, 'Missing native TVM environment.');
  const source = record(native.source, 'Missing native TVM source.');
  const python = record(native.pythonPackage, 'Missing TVM Python package.');
  assert.deepEqual(source.patches, [], 'Native build reports patched TVM.');
  assert.equal(python.version, report.tvmVersion, 'Native report TVM versions disagree.');
  return pin(report.tvmVersion, source.revision);
}
export async function extractTvmPin(
  modelId: string,
  data: RecordValue,
  readReference: (value: unknown) => Promise<RecordValue>
): Promise<Toolchain> {
  switch (modelId) {
    case 'kanana-2-v-decide-3b-2611':
    case 'strands-decider-e4b-gemma4-v1-2610':
      return nestedTvm(data, 'tvm');
    case 'mapika-decider-2b-v12':
    case 'strands-decider-2b-qwen3.5-v1-2610':
      return nestedTvm(data, 'toolchain');
    case 'strands-decider-e2b-gemma4-v1-2610':
      return pin(data.tvmVersion, data.tvmCommit);
    case 'strands-decider-e2b-gemma4-v2-2611': {
      const first = nativeTvm(await readReference(data.nativeBuild));
      assert.deepEqual(
        nativeTvm(await readReference(data.nativeReplay)),
        first,
        'Pinned native builds use different TVM toolchains.'
      );
      return first;
    }
    case e4bPin.modelId: {
      const expected = pin(e4bPin.tvmVersion, e4bPin.tvmRevision);
      assert.equal(data.tvmRevision, expected.tvmSourceRevision, 'E4B conversion TVM revision differs.');
      return expected;
    }
    default:
      throw new Error(`No pinned TVM toolchain policy for ${modelId}.`);
  }
}
/** Resolve only hash-pinned provenance; missing metadata never becomes a guessed version. */
export async function loadTvmPin(root: string, modelId: string): Promise<Toolchain> {
  const manifest = await pinnedJson(root, {
    path: 'packages/web-decision/src/catalog/model-provenance.json',
    sha256: MODEL_PROVENANCE_MANIFEST_SHA256
  });
  assert.ok(Array.isArray(manifest.models));
  const matches = manifest.models
    .map((item) => record(item, 'Invalid provenance entry.'))
    .filter((item) => item.modelId === modelId);
  assert.equal(matches.length, 1, 'Missing unique model provenance.');
  assert.equal(matches[0]!.status, 'verified', 'Model provenance is not verified.');
  const evidence = await pinnedJson(resolve(root, 'packages/web-decision'), matches[0]!.evidence);
  assert.equal(evidence.modelId, modelId);
  const conversion = record(evidence.conversion, 'Missing conversion provenance.');
  const toolchain = await pinnedJson(root, conversion.toolchain);
  return extractTvmPin(modelId, toolchain, (ref) => pinnedJson(root, ref));
}

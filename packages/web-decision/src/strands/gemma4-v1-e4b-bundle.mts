import {sha256} from '../assets.js';
import {WebDecisionError} from '../kev.js';
import {E4B_V1_STATIC} from './gemma4-v1-e4b-assets.mjs';

type Manifest = Readonly<{bytes: Uint8Array; sha256: string; irSha256: string}>;
export type E4BV1Bindings = Readonly<{
  layers: readonly Readonly<{project: Manifest; tail: Manifest; perLayer: Manifest}>[];
  norm: Manifest;
  head: Manifest;
}>;
const invalid = () => new WebDecisionError('INVALID_ASSET', 'Invalid E4B graph binding bundle.');
function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw invalid();
  return value as Record<string, unknown>;
}
async function decode(value: unknown, stage: string, ir: string, layer?: number): Promise<Manifest> {
  const entry = object(value);
  if (typeof entry.base64 !== 'string' || typeof entry.sha256 !== 'string' || !/^[a-f0-9]{64}$/u.test(entry.sha256))
    throw invalid();
  let bytes: Uint8Array, parsed: Record<string, unknown>;
  try {
    const binary = atob(entry.base64);
    bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
    parsed = object(JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(bytes)));
  } catch {
    throw invalid();
  }
  if (
    (await sha256(bytes)) !== entry.sha256 ||
    parsed[`${stage}_ir_sha256`] !== ir ||
    !Array.isArray(parsed[stage]) ||
    (layer !== undefined && parsed.layer !== layer)
  )
    throw invalid();
  return {bytes, sha256: entry.sha256, irSha256: ir};
}
function stageHash(stages: Record<string, unknown>, name: string): string {
  const value = stages[name];
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/u.test(value)) throw invalid();
  return value;
}
export async function decodeE4BV1Bindings(bytes: ArrayBuffer): Promise<E4BV1Bindings> {
  if ((await sha256(bytes)) !== E4B_V1_STATIC.bindings.sha256) throw invalid();
  let bundle: Record<string, unknown>;
  try {
    bundle = object(JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(bytes)));
  } catch {
    throw invalid();
  }
  if (
    bundle.format !== 'private-e4b-v1-bindings-v1' ||
    bundle.graph_sha256 !== E4B_V1_STATIC.graph.sha256 ||
    !Array.isArray(bundle.layers) ||
    bundle.layers.length !== 42
  )
    throw invalid();
  const stages = object(bundle.stage_ir_sha256),
    layers = [];
  for (let index = 0; index < 42; index++) {
    const row = object(bundle.layers[index]);
    const family = index < 24 ? (index % 6 === 5 ? 5 : 0) : index % 6 === 5 ? 29 : 24;
    if (row.layer !== index || row.family !== family) throw invalid();
    layers.push({
      project: await decode(row.layerManifest, 'project', stageHash(stages, `project${family}`), index),
      tail: await decode(row.layerManifest, 'tail', stageHash(stages, `tail${family}`), index),
      perLayer: await decode(row.perLayerManifest, 'per_layer', stageHash(stages, 'per_layer'), index)
    });
  }
  return {
    layers,
    norm: await decode(bundle.norm, 'norm', stageHash(stages, 'norm')),
    head: await decode(bundle.head, 'head', stageHash(stages, 'head'))
  };
}

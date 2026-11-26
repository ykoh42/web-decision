import {readVerifiedAsset, sha256, type AssetFileMetadata} from '../assets.js';
import {WebDecisionError} from '../kev.js';

export type Gemma4V2Artifact = Readonly<{
  base: URL;
  name: string;
  metadata: AssetFileMetadata;
  inlineUrl?: string;
}>;

/** Bundlers may rename an asset or embed its bytes in the JavaScript module. */
export function gemma4V2ArtifactUrl(
  url: URL,
  originalName: string,
  metadata: AssetFileMetadata,
  base: URL
): Gemma4V2Artifact {
  if (url.protocol === 'data:') return {base, name: originalName, metadata, inlineUrl: url.href};
  const name = decodeURIComponent(url.pathname.slice(url.pathname.lastIndexOf('/') + 1));
  return {base: new URL('.', url), name, metadata};
}

export async function readGemma4V2Artifact(
  {base, name, metadata, inlineUrl}: Gemma4V2Artifact,
  options: Parameters<typeof readVerifiedAsset>[3] = {},
  read: typeof readVerifiedAsset = readVerifiedAsset
): Promise<ArrayBuffer> {
  if (!inlineUrl) return read(base, {files: {[name]: metadata}}, name, options);
  options.signal?.throwIfAborted();
  const fail = () => new WebDecisionError('INVALID_ASSET', 'Invalid bundled Gemma 4 v2 asset: ' + name);
  const prefix = /^data:[^,]*;base64,/u.exec(inlineUrl)?.[0];
  if (!prefix || inlineUrl.length - prefix.length !== Math.ceil(metadata.bytes / 3) * 4) throw fail();
  let bytes: Uint8Array<ArrayBuffer>;
  try {
    bytes = Uint8Array.from(atob(inlineUrl.slice(prefix.length)), (character) => character.charCodeAt(0));
  } catch {
    throw fail();
  }
  if (bytes.length !== metadata.bytes) throw fail();
  const digest = await sha256(bytes);
  options.signal?.throwIfAborted();
  if (digest !== metadata.sha256) throw fail();
  // Embedded bytes stay available whenever the application module is available.
  options.onCacheStatus?.(true);
  return bytes.buffer;
}

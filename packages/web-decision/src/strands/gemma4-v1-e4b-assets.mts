import type {AssetFileMetadata} from '../assets.js';
import {WebDecisionError} from '../kev.js';

// Internal candidate pins. Public catalog registration remains a separate release gate.
export const E4B_V1_STATIC = {
  graph: {bytes: 5927120, sha256: '22d0508a753e3d55f1d5b307aa99bacd6f262a0d3adfd46785ddb900f6a14749'},
  bindings: {bytes: 1076661, sha256: '0aaeaef6044e4e3e005396bfd5907bbf010f203a61d93c6cbedd4add3c1c2adf'},
  baseInventory: {bytes: 1175613, sha256: '93de4a6c10d7ed50b51da6a8c89a4def3b551dca5e1afd68b0842de0f0112b7a'},
  adapterInventory: {bytes: 74559, sha256: '60e421099cca258e7797d71adbe8d92540a391ff728f4126063c84b4e4277f5b'},
  headInventory: {bytes: 1130, sha256: '7fa8c94a9dc4af9c7226aa2d5893bd98548bd8e5aa5bf38c4037f7abf818c885'},
  tokenizer: {bytes: 32170223, sha256: '30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd'},
  tokenizerConfig: {bytes: 3729, sha256: '3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999'}
} as const;
export type E4BV1StaticRole = keyof typeof E4B_V1_STATIC;
export type E4BV1StaticAsset = Readonly<{base: URL; name: string; metadata: AssetFileMetadata}>;
export type E4BV1StaticAssets = Readonly<Record<E4BV1StaticRole, E4BV1StaticAsset>>;

/** Reject missing or changed candidate artifacts before loading or offline preparation. */
export function validateE4BV1StaticAssets(value: E4BV1StaticAssets): E4BV1StaticAssets {
  const roles = Object.keys(E4B_V1_STATIC) as E4BV1StaticRole[];
  if (!value || typeof value !== 'object' || Object.keys(value).length !== roles.length)
    throw new WebDecisionError('INVALID_ASSET', 'E4B requires every pinned static asset.');
  const pairs = roles.map((role) => {
    const item = value[role],
      expected = E4B_V1_STATIC[role];
    if (
      !item ||
      !(item.base instanceof URL) ||
      typeof item.name !== 'string' ||
      !item.name ||
      !item.metadata ||
      item.metadata.bytes !== expected.bytes ||
      item.metadata.sha256 !== expected.sha256
    )
      throw new WebDecisionError('INVALID_ASSET', `E4B ${role} asset differs from its pin.`);
    return [role, {base: new URL(item.base.href), name: item.name, metadata: {...item.metadata}}] as const;
  });
  return Object.fromEntries(pairs) as E4BV1StaticAssets;
}

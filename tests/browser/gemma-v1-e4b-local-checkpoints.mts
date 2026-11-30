import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {open, readFile, type FileHandle} from 'node:fs/promises';
import {join} from 'node:path';
import type {BrowserContext, Route} from '@playwright/test';
import {checkpointResponses, verifyCheckpointFile} from '../../scripts/release/strands-gemma4-v2-local-checkpoint.mjs';

const files = {
  base: {
    inventory: 'base.inventory.json',
    inventorySha256: '93de4a6c10d7ed50b51da6a8c89a4def3b551dca5e1afd68b0842de0f0112b7a',
    repository: 'google/gemma-4-E4B-it',
    revision: 'ee0ef6023621cff504d758262d4e04895a5af4a2',
    file: 'model.safetensors',
    bytes: 15_992_595_884,
    sha256: 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503'
  },
  adapter: {
    inventory: 'adapter.inventory.json',
    inventorySha256: '60e421099cca258e7797d71adbe8d92540a391ff728f4126063c84b4e4277f5b',
    repository: 'StrandsAgents/strands-decider-E4B-gemma4-v1-2610',
    revision: '1344d44397c457f3be34b8ff15c593b41248c6bf',
    file: 'lora/adapter_model.safetensors',
    bytes: 418_644_768,
    sha256: '0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944'
  },
  head: {
    inventory: 'head.inventory.json',
    inventorySha256: '7fa8c94a9dc4af9c7226aa2d5893bd98548bd8e5aa5bf38c4037f7abf818c885',
    repository: 'StrandsAgents/strands-decider-E4B-gemma4-v1-2610',
    revision: '1344d44397c457f3be34b8ff15c593b41248c6bf',
    file: 'head.safetensors',
    bytes: 15_755_752,
    sha256: '609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113'
  }
} as const;

type Role = keyof typeof files;
type Inventory = {
  repository: string;
  revision: string;
  file: string;
  bytes: number;
  sha256: string;
  chunks: readonly (readonly [number, number, string])[];
};
const sha256 = (data: Uint8Array) => createHash('sha256').update(data).digest('hex');

/** Validate the actual installed inventory before using local checkpoint bytes as HTTP responses. */
export function readE4BV1Inventory(role: Role, bytes: Buffer): Inventory {
  const expected = files[role];
  assert.equal(sha256(bytes), expected.inventorySha256, `E4B ${role} inventory differs.`);
  const inventory = JSON.parse(bytes.toString()) as Inventory;
  for (const key of ['repository', 'revision', 'file', 'bytes', 'sha256'] as const)
    assert.equal(inventory[key], expected[key], `E4B ${role} ${key} differs.`);
  assert.ok(Array.isArray(inventory.chunks) && inventory.chunks.length > 0);
  return inventory;
}

async function readRange(handle: FileHandle, offset: number, length: number) {
  const buffer = Buffer.alloc(length);
  let read = 0;
  while (read < length) {
    const result = await handle.read(buffer, read, length - read, offset + read);
    if (!result.bytesRead) break;
    read += result.bytesRead;
  }
  return buffer.subarray(0, read);
}

/** Substitute verified local ranges only for diagnostics; this does not prove a remote download. */
export async function routeE4BV1LocalCheckpoints(
  context: BrowserContext,
  installedRoot: string,
  paths: Record<Role, string>
) {
  const opened: {
    url: string;
    handle: FileHandle;
    handler: (route: Route) => Promise<void>;
    inventory: Inventory;
    evidence: () => unknown;
  }[] = [];
  try {
    for (const role of ['base', 'adapter', 'head'] as const) {
      const entry = files[role];
      const inventory = readE4BV1Inventory(
        role,
        await readFile(join(installedRoot, 'assets/strands-gemma4-v1-e4b', entry.inventory))
      );
      const handle = await open(paths[role], 'r');
      try {
        await verifyCheckpointFile(handle, inventory);
        const responder = checkpointResponses(inventory, (offset, length) => readRange(handle, offset, length));
        const url = `https://huggingface.co/${entry.repository}/resolve/${entry.revision}/${entry.file}`;
        let served = 0;
        const handler = async (route: Route) => {
          await responder.serve(route);
          served++;
          if (served % 512 === 0) console.log(`E4B ${role}: ${served} verified local range responses`);
        };
        await context.route(url, handler);
        opened.push({url, handle, handler, inventory, evidence: responder.evidence});
      } catch (error) {
        await handle.close();
        throw error;
      }
    }
  } catch (error) {
    for (const item of opened) {
      await context.unroute(item.url, item.handler);
      await item.handle.close();
    }
    throw error;
  }
  return {
    evidence: () => ({
      mode: 'verified-local-checkpoints-http-range',
      wholeCheckpointOnlineDownloadVerified: false,
      sources: Object.fromEntries(
        opened.map((item) => [item.url, {sha256: item.inventory.sha256, ranges: item.evidence()}])
      )
    }),
    async close() {
      const results = await Promise.allSettled(
        opened.map(async (item) => {
          try {
            await context.unroute(item.url, item.handler);
            await verifyCheckpointFile(item.handle, item.inventory);
          } finally {
            await item.handle.close();
          }
        })
      );
      const failed = results.find((result) => result.status === 'rejected');
      if (failed?.status === 'rejected') throw failed.reason;
    }
  };
}

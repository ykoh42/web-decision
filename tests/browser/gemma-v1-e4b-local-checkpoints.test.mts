import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {readE4BV1Inventory} from './gemma-v1-e4b-local-checkpoints.mjs';

for (const role of ['base', 'adapter', 'head'] as const) {
  test(`E4B local ${role} source accepts only the pinned installed inventory`, async () => {
    const path = new URL(
      `../../packages/web-decision/assets/strands-gemma4-v1-e4b/${role}.inventory.json`,
      import.meta.url
    );
    const bytes = await readFile(path);
    const inventory = readE4BV1Inventory(role, bytes);
    assert.ok(inventory.bytes > 0);
    assert.ok(inventory.chunks.length > 0);
    const tampered = Buffer.from(bytes);
    tampered[tampered.length - 1] = tampered[tampered.length - 1]! ^ 1;
    assert.throws(() => readE4BV1Inventory(role, tampered), /inventory differs/);
  });
}

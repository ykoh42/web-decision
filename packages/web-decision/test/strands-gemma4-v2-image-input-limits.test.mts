import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {createGemma4V2CuratedAdapter} from '../src/curated/adapters/strands-gemma4-v2.mts';
import {createGemma4V2ImagePreparer, prepareGemma4V2EncodedImage} from '../src/strands/gemma4-v2-image.mts';
import {GEMMA4_V2_MODEL} from '../src/strands/gemma4-v2-loader.mts';
import {createGemma4V2Session, type Gemma4V2RunnerInput} from '../src/strands/gemma4-v2-session.mts';
import {decodeStrandsImage, preprocessQwen35Image} from '../src/strands/qwen35-image-input.mts';

const png = () => readFile(new URL('./fixtures/strands-gemma4-v2-matrix/1x1.png', import.meta.url));

test('the adapter preserves five real images without an extra image-count limit', async () => {
  const calls: Gemma4V2RunnerInput[] = [];
  const session = createGemma4V2Session({
    tokenizer: {
      encode(text) {
        return {ids: [...new TextEncoder().encode(text)]};
      }
    },
    runner: {
      async run(input) {
        calls.push(input);
        return [0, 0];
      },
      releaseCachedMemory() {},
      dispose() {}
    },
    prepareImage: createGemma4V2ImagePreparer().prepareImage,
    modelName: GEMMA4_V2_MODEL,
    temperature: 1.5456,
    softcap: 30
  });
  const adapter = createGemma4V2CuratedAdapter(
    async () => ({
      ...session,
      async prepareOffline() {},
      async isOfflineReady() {
        return false;
      }
    }),
    async () => null
  );
  const model = await adapter.loadModel({cache: false}, {modelId: GEMMA4_V2_MODEL});
  const encoded = (await png()).toString('base64');
  try {
    await model.systemOne({state: '', images: Array(5).fill(encoded), questions: {q: {instructions: 'yes?'}}});
    assert.equal(calls.length, 1);
    assert.equal(calls[0]!.images.length, 5);
    assert.deepEqual(
      calls[0]!.imageSpans.map((span) => span.end - span.start),
      [256, 256, 256, 256, 256]
    );
  } finally {
    await model.dispose();
  }
});

test('encoded PNG byte length matches the original 16 MiB boundary', async () => {
  const input = await png();
  const bytes = Buffer.alloc(16 * 1024 * 1024 + 1);
  input.copy(bytes);
  const maximum = bytes.subarray(0, bytes.length - 1).toString('base64');
  const accepted = await prepareGemma4V2EncodedImage(maximum);
  assert.equal(accepted.tokens, 256);
  const oversized = bytes.toString('base64');
  await assert.rejects(prepareGemma4V2EncodedImage(oversized), /byte limit/i);
});

test('invalid PNG dimensions and pixel limits name the requesting model', async () => {
  const bytes = await png();
  for (const [width, height, name, reason] of [
    [0, 1, 'TypeError', 'image dimensions must be positive safe integers.'],
    [4097, 4096, 'RangeError', 'images may contain at most 16,777,216 pixels.']
  ] as const) {
    // Replace the IHDR dimensions. Both failures occur before pixel decoding.
    bytes.writeUInt32BE(width, 16);
    bytes.writeUInt32BE(height, 20);
    const encoded = bytes.toString('base64');
    await assert.rejects(preprocessQwen35Image(encoded), {name, message: `Qwen3.5 ${reason}`});
    await assert.rejects(prepareGemma4V2EncodedImage(encoded), {name, message: `Gemma 4 v2 ${reason}`});
  }
});

test('Python whitespace around image data retains pixels while internal whitespace is rejected', async () => {
  const encoded = (await png()).toString('base64');
  const options = {maxImagePixels: 4096 * 4096};
  const expected = await decodeStrandsImage(encoded, options);
  const whitespace = [
    ...Array.from({length: 5}, (_, index) => 9 + index),
    ...Array.from({length: 5}, (_, index) => 0x1c + index),
    0x85,
    0xa0,
    0x1680,
    ...Array.from({length: 11}, (_, index) => 0x2000 + index),
    0x2028,
    0x2029,
    0x202f,
    0x205f,
    0x3000
  ];
  for (const point of whitespace) {
    const character = String.fromCodePoint(point);
    assert.deepEqual(await decodeStrandsImage(character + encoded + character, options), expected);
  }
  await assert.rejects(decodeStrandsImage(encoded.slice(0, 4) + ' ' + encoded.slice(4), options));
  await assert.rejects(decodeStrandsImage('\ufeff' + encoded, options));
});

test('long malformed image whitespace is rejected without stalling the event loop', async () => {
  const source = new URL('../src/strands/qwen35-image-input.mts', import.meta.url).href;
  const code = `import {decodeStrandsImage} from ${JSON.stringify(source)};
    try {
      await decodeStrandsImage('A' + ' '.repeat(1_000_000) + 'A', {maxImagePixels: 1, maxImageBytes: 16});
      process.exitCode = 2;
    } catch (error) {
      if (!(error instanceof TypeError)) process.exitCode = 3;
    }`;
  const child = spawn(process.execPath, ['--import', 'tsx', '--input-type=module', '--eval', code], {stdio: 'ignore'});
  const result = await new Promise<{code: number | null; signal: NodeJS.Signals | null}>((resolve, reject) => {
    const timer = setTimeout(() => child.kill('SIGKILL'), 5000);
    child.once('error', reject);
    child.once('close', (code, signal) => {
      clearTimeout(timer);
      resolve({code, signal});
    });
  });
  assert.deepEqual(result, {code: 0, signal: null});
});

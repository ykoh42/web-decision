import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import {test} from 'node:test';
import {init as initJpeg} from '@jsquash/jpeg/decode.js';
import {decodeStrandsImage} from '../src/strands/qwen35-image-input.mts';
import {prepareGemma4V2EncodedImage} from '../src/strands/gemma4-v2-image.mts';

const fixture = new URL('./fixtures/strands-jpeg-exif/portrait.jpg', import.meta.url);
const require = createRequire(import.meta.url);
const upright = 'c4338e6044dbe64bb194ef0eda699b7f10ebd9c60010a772ed5c821ec0fa22af';
const rotated = 'a8732cd57bb7dd08130472aeaf293df27b2ed2b2bc309b7afa8e7c6bd8adeb33';
const malformed = Buffer.from('5a5a002a00000008', 'hex');
const pixelLimit = 4096 * 4096;
const rawOptions = {maxImagePixels: pixelLimit, modelName: 'Gemma 4 v2'};
const gemmaCodecs = {prepareJpeg: async () => {}, loadMagick: async () => new Uint8Array()};

function orientation(value: number): Buffer {
  const tiff = Buffer.from('4d4d002a00000008000101120003000000010000000000000000', 'hex');
  tiff.writeUInt16BE(value, 18);
  return tiff;
}

function withExif(jpeg: Buffer, fragments: readonly Buffer[]): Buffer {
  const markers = fragments.map((tiff) => {
    const marker = Buffer.from([0xff, 0xe1, 0, 0]);
    marker.writeUInt16BE(tiff.length + 8, 2);
    return Buffer.concat([marker, Buffer.from('Exif\0\0'), tiff]);
  });
  return Buffer.concat([jpeg.subarray(0, 2), ...markers, jpeg.subarray(2)]);
}

test('Strands JPEG APP1 continuations and duplicates reproduce pinned Pillow pixels', async () => {
  await initJpeg({wasmBinary: await readFile(require.resolve('@jsquash/jpeg/codec/dec/mozjpeg_dec.wasm'))});
  const jpeg = await readFile(fixture);
  const exif = orientation(6);
  const highestCount = Buffer.from('4d4d002a00000008ffff', 'hex');
  const highestOffset = Buffer.from('4d4d002affffffff', 'hex');
  const hugeValueCount = Buffer.from('4d4d002a00000008000101120003ffffffffffffffff', 'hex');
  const rows = [
    ['original', [], false],
    ['one EXIF', [exif], true],
    ['first IFD orientation', [exif, orientation(1)], true],
    ['orientation from first IFD only', [orientation(1), exif], false],
    ['continuation across the TIFF header', [exif.subarray(0, 7), exif.subarray(7)], true],
    ['continuation inside the orientation tag', [exif.subarray(0, 18), exif.subarray(18)], true],
    ['incomplete entry', [exif.subarray(0, 20)], false],
    ['IFD count ends at input', [highestCount], false],
    ['IFD offset ends past input', [highestOffset], false],
    ['orientation value count ends past input', [hugeValueCount], false],
    ['non-DPI JPEG with malformed optional TIFF', [malformed], false],
    [
      'many pieces joined as one TIFF',
      [...Array.from(exif, (value) => Buffer.from([value])), ...Array.from({length: 2000}, () => Buffer.alloc(56))],
      true
    ]
  ] as const;
  for (const [label, parts, rotate] of rows) {
    const encoded = withExif(jpeg, parts).toString('base64');
    const decoded = await decodeStrandsImage(encoded, rawOptions);
    const dimensions = rotate ? [7, 11] : [11, 7];
    assert.deepEqual([decoded.width, decoded.height], dimensions, label);
    assert.equal(createHash('sha256').update(decoded.rgb).digest('hex'), rotate ? rotated : upright, label);
    const image = await prepareGemma4V2EncodedImage(encoded, {codecs: gemmaCodecs});
    assert.deepEqual([image.width, image.height, image.tokens], [...dimensions, 260], label);
  }
});

test('JPEG container and DPI-gated TIFF errors stop before codec execution', async () => {
  const jpeg = await readFile(fixture);
  const withDpi = Buffer.from(jpeg);
  const app0 = withDpi.indexOf(Buffer.from([0xff, 0xe0]));
  assert.ok(app0 >= 2);
  withDpi[app0 + 11] = 1;
  const bytes = withExif(withDpi, [malformed]);
  const options = {
    ...rawOptions,
    async prepareJpeg() {
      assert.fail('Invalid input reached the JPEG decoder.');
    }
  };
  await assert.rejects(decodeStrandsImage(bytes.toString('base64'), options), /EXIF byte order/u);
  await assert.rejects(
    decodeStrandsImage(bytes.subarray(0, 10).toString('base64'), options),
    /JPEG segment is truncated/u
  );
  await assert.rejects(
    decodeStrandsImage(bytes.toString('base64'), {...options, maxImageBytes: bytes.length - 1}),
    /byte limit/u
  );
});

test('many one-byte EXIF fragments retain split TIFF orientation', async () => {
  await initJpeg({wasmBinary: await readFile(require.resolve('@jsquash/jpeg/codec/dec/mozjpeg_dec.wasm'))});
  const jpeg = await readFile(fixture);
  const tiff = orientation(6);
  const header = withExif(Buffer.from([0xff, 0xd8, 0xff, 0xd9]), [tiff.subarray(0, 7), tiff.subarray(7)]);
  const fragment = Buffer.from('ffe1000945786966000000', 'hex');
  const trailing = Buffer.allocUnsafe(fragment.length * 200_000);
  for (let offset = 0; offset < trailing.length; offset += fragment.length) fragment.copy(trailing, offset);
  const encoded = Buffer.concat([header.subarray(0, -2), trailing, jpeg.subarray(2)]).toString('base64');
  const decoded = await decodeStrandsImage(encoded, {...rawOptions, maxImageBytes: 16 * 1024 * 1024});
  assert.deepEqual([decoded.width, decoded.height], [7, 11]);
  assert.equal(createHash('sha256').update(decoded.rgb).digest('hex'), rotated);
});

test('progressive JPEG preserves Pillow pixels with XMP, ICC, restart markers and APP1 between scans', async () => {
  await initJpeg({wasmBinary: await readFile(require.resolve('@jsquash/jpeg/codec/dec/mozjpeg_dec.wasm'))});
  const fixture = new URL('./fixtures/strands-jpeg-exif/progressive-metadata.jpg', import.meta.url);
  const image = await decodeStrandsImage((await readFile(fixture)).toString('base64'), rawOptions);
  assert.deepEqual([image.width, image.height], [48, 80]);
  assert.equal(
    createHash('sha256').update(image.rgb).digest('hex'),
    '15dd287daaf8cdf1b23feff69edf7bc1bec52f2f09995fcd5a00588902dc02ba'
  );
});

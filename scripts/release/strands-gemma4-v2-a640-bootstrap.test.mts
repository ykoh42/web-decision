import assert from 'node:assert/strict';
import test from 'node:test';
import {assertA640BootstrapShape} from './strands-gemma4-v2-a640-bootstrap.mts';
import {gemmaV2ArchiveTokenizerSha256} from '../../tests/browser/gemma-v2-exact-archive-page.mts';

test('synthetic offline bootstrap requires own tokenizer and exact JS-only response set', () => {
  const scorer = 'dist/strands-gemma4-v2-example.js';
  const served = {'dist/index.js': 'a'.repeat(64), [scorer]: 'b'.repeat(64)};
  const evidence = {served, tokenizerSha256: gemmaV2ArchiveTokenizerSha256, tokenizerServed: true};
  assert.doesNotThrow(() => assertA640BootstrapShape(evidence, scorer));
  assert.throws(() => assertA640BootstrapShape(undefined, scorer));
  assert.throws(() => assertA640BootstrapShape({...evidence, tokenizerServed: false}, scorer));
  assert.throws(() => assertA640BootstrapShape({...evidence, tokenizerSha256: '0'.repeat(64)}, scorer));
  assert.throws(() =>
    assertA640BootstrapShape({...evidence, served: {'dist/index.js': served['dist/index.js']}}, scorer)
  );
  assert.throws(() =>
    assertA640BootstrapShape({...evidence, served: {...served, 'dist/gemma4-v2/graph.wasm': 'c'.repeat(64)}}, scorer)
  );
  assert.throws(() => assertA640BootstrapShape({...evidence, served: {...served, [scorer]: 'bad'}}, scorer));
});

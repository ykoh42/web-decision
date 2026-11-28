import assert from 'node:assert/strict';
import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {test} from 'node:test';
import {withTemporaryDirectory} from './temporary-directories.ts';

test('consumers can reuse the archive without occupying disk at the same time', () => {
  const directories: string[] = [];
  const result = withTemporaryDirectory('package-test-pack-', (pack) => {
    directories.push(pack);
    const archive = join(pack, 'fixture.tgz');
    writeFileSync(archive, 'fixture');
    const npm = withTemporaryDirectory('package-test-npm-', (consumer) => {
      directories.push(consumer);
      assert.equal(readFileSync(archive, 'utf8'), 'fixture');
      writeFileSync(join(consumer, 'installed.txt'), 'npm fixture');
      return consumer;
    });
    return withTemporaryDirectory('package-test-pnpm-', (consumer) => {
      directories.push(consumer);
      assert.notEqual(consumer, npm);
      assert.equal(existsSync(npm), false);
      assert.equal(readFileSync(archive, 'utf8'), 'fixture');
      writeFileSync(join(consumer, 'installed.txt'), 'pnpm fixture');
      return 42;
    });
  });
  assert.equal(result, 42);
  assert.ok(directories.every((directory) => !existsSync(directory)));
});

const stepNames = ['pack', 'npm', 'pnpm'] as const;
for (const failedStep of stepNames) {
  test(`a ${failedStep} failure cleans its scope and stops subsequent work`, () => {
    const steps: string[] = [];
    const directories: string[] = [];
    const failure = new Error('synthetic package failure');
    function record(step: string, directory: string) {
      steps.push(step);
      directories.push(directory);
      writeFileSync(join(directory, 'partial'), 'fixture');
      if (step === failedStep) throw failure;
    }
    assert.throws(
      () =>
        withTemporaryDirectory('package-test-pack-', (pack) => {
          record('pack', pack);
          withTemporaryDirectory('package-test-npm-', (npm) => record('npm', npm));
          withTemporaryDirectory('package-test-pnpm-', (pnpm) => record('pnpm', pnpm));
        }),
      (error) => error === failure
    );
    assert.deepEqual(steps, stepNames.slice(0, stepNames.indexOf(failedStep) + 1));
    assert.ok(directories.every((directory) => !existsSync(directory)));
  });
}

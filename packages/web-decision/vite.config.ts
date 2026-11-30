import {defineConfig, type Plugin} from 'vite';
import {fileURLToPath} from 'node:url';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {APPROVED_MODEL_IDS} from './src/catalog/public-catalog.generated.ts';

// The package builds against the exact pinned upstream TVM WebGPU source.
export function assertPinnedWebgpuHash(actual: string): void {
  if (actual !== '77003ab2bc6c7ae103b38fb52c12a5a7a3d49597260b43f010deaacc5d65b7c1') {
    throw new Error('The TVM WebGPU source differs from the pinned upstream revision.');
  }
}

export function tvmRuntimeImportWithoutTypeMarker(source: string): string | null {
  const marker = '?web-decision-runtime';
  const prefix = '../../../../.toolchains/apache-tvm-src/web/src/';
  if (
    source !== `${prefix}runtime.ts${marker}` &&
    source !== `${prefix}compact.ts${marker}` &&
    source !== `${prefix}webgpu.ts${marker}`
  )
    return null;
  return source.slice(0, -marker.length);
}

export function resolveTvmTypeBoundary(): Plugin {
  return {
    name: 'resolve-tvm-type-boundary',
    enforce: 'pre',
    resolveId(source, importer) {
      const target = tvmRuntimeImportWithoutTypeMarker(source);
      return target ? this.resolve(target, importer, {skipSelf: true}) : null;
    }
  };
}

export function createTvmSourceMarkerPlugin(approvedModelIds: readonly string[] = APPROVED_MODEL_IDS): Plugin {
  return {
    name: 'normalize-tvm-source-markers',
    generateBundle(_options, bundle) {
      let sawMarker = false;
      for (const item of Object.values(bundle)) {
        if (item.type !== 'chunk') continue;
        // Rolldown emits source paths as comments. Their number of ../ segments
        // depends on the checkout location, even when the code is identical.
        const marker = /^\/\/ (?:\.\.\/)*\.toolchains\/apache-tvm-src\/web\/src\//m;
        if (!marker.test(item.code)) continue;
        sawMarker = true;
        item.code = item.code.replace(/^\/\/ (?:\.\.\/)*\.toolchains\/apache-tvm-src\/web\/src\//gm, '// [TVM]/');
      }
      if (!sawMarker && approvedModelIds.length > 0)
        throw new Error('Expected TVM source markers in the approved model bundle');
      for (const item of Object.values(bundle)) {
        if (item.type !== 'chunk') continue;
        item.code = item.code.replace(/^\/\/ (?:\.\.\/)*.*?\/node_modules\//gm, '// [dependency]/');
      }
    }
  };
}

export default defineConfig({
  base: './',
  plugins: [
    resolveTvmTypeBoundary(),
    {
      name: 'preserve-gemma4-v1-runtime-asset-urls',
      enforce: 'pre',
      resolveFileUrl({fileName, relativePath}) {
        if (!fileName.startsWith('gemma4-v1/')) return null;
        return `new URL(${JSON.stringify('./' + relativePath + '?no-inline')}, import.meta.url).href`;
      }
    },
    {
      name: 'verify-pinned-webgpu-source',
      buildStart() {
        const path = fileURLToPath(new URL('../../.toolchains/apache-tvm-src/web/src/webgpu.ts', import.meta.url));
        assertPinnedWebgpuHash(createHash('sha256').update(readFileSync(path)).digest('hex'));
      }
    },
    {
      name: 'emit-e4b-rotary-assets',
      buildStart() {
        if (!(APPROVED_MODEL_IDS as readonly string[]).includes('strands-decider-e4b-gemma4-v2-2611')) return;
        // E2B and E4B have identical rotary bytes. Explicit filenames preserve the
        // independently pinned E4B deployment paths when Rolldown deduplicates URL imports.
        for (const name of ['rope-global.f32', 'rope-local.f32']) {
          const source = new URL('./assets/strands-gemma4-v2-e4b/' + name, import.meta.url);
          this.emitFile({type: 'asset', fileName: 'gemma4-e4b-v2/' + name, source: readFileSync(source)});
        }
      }
    },
    createTvmSourceMarkerPlugin()
  ],
  resolve: {alias: [{find: 'ws', replacement: fileURLToPath(new URL('./src/browser-only-ws.ts', import.meta.url))}]},
  build: {
    lib: {
      entry: fileURLToPath(new URL('./src/curated/index.ts', import.meta.url)),
      formats: ['es'],
      fileName: () => 'index.js'
    },
    target: 'es2022',
    minify: false,
    rollupOptions: {
      external: ['@huggingface/tokenizers'],
      output: {
        assetFileNames(assetInfo) {
          const sourcePath = assetInfo.originalFileName?.replaceAll('\\', '/') ?? '';
          if (sourcePath.includes('assets/strands-gemma4-v1-e4b/')) return 'gemma4-v1-e4b/[name].[ext]';
          if (sourcePath.includes('assets/strands-gemma4-v1/')) return 'gemma4-v1/[name].[ext]';
          if (sourcePath.includes('assets/strands-gemma4-v2/')) return 'gemma4-v2/[name].[ext]';
          if (sourcePath.includes('assets/strands-gemma4-v2-e4b/')) return 'gemma4-e4b-v2/[name].[ext]';
          return sourcePath.includes('assets/qwen35/') ? 'qwen35/[hash]/[name].[ext]' : '[name].[ext]';
        }
      }
    }
  }
});

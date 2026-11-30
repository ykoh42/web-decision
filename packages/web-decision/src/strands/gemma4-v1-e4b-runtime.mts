import {WebDecisionError} from '../kev.js';
import {createPolyfillWASI, instantiate} from '../runtime/tvm.generated.mjs';
import {createE4BV1OwnedRunner} from './gemma4-v1-e4b-runner.mjs';
import {createResettableE4BRunner} from './gemma4-v1-e4b-resettable.mjs';
import type {E4BV1RunnerFactory} from './gemma4-v1-e4b-loader.mjs';
import type {Gemma4V1E4BOwnedRunner} from './gemma4-v1-e4b-session.mjs';
import {
  combineGemma4V2Signals,
  disposeGemma4V2Runtime,
  watchGemma4V2Device,
  withGemma4V2GpuErrors
} from './gemma4-v2-gpu-errors.mjs';

async function createE4BV1TvmRunnerOnce({
  graph,
  bindings,
  sources,
  signal
}: Parameters<E4BV1RunnerFactory>[0]): Promise<Gemma4V1E4BOwnedRunner> {
  signal?.throwIfAborted();
  if (typeof navigator === 'undefined' || !navigator.gpu)
    throw new WebDecisionError('UNSUPPORTED_ENVIRONMENT', 'WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'});
  signal?.throwIfAborted();
  if (!adapter) throw new WebDecisionError('UNSUPPORTED_ENVIRONMENT', 'No WebGPU adapter is available.');
  const limits = adapter.limits;
  const gpu = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: limits.maxBufferSize,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup
    }
  });
  const lifecycle = watchGemma4V2Device(gpu);
  let runtime: Awaited<ReturnType<typeof instantiate>> | undefined,
    scoped = false;
  try {
    signal?.throwIfAborted();
    runtime = await instantiate(graph, createPolyfillWASI());
    signal?.throwIfAborted();
    if (lifecycle.lost) throw lifecycle.signal.reason;
    runtime.initWebGPU(gpu);
    runtime.beginScope();
    scoped = true;
    const device = runtime.webgpu(),
      vm = runtime.createVirtualMachine(device),
      owned = runtime;
    const runner = createE4BV1OwnedRunner({
      runtime: owned as Parameters<typeof createE4BV1OwnedRunner>[0]['runtime'],
      device,
      vm,
      sources,
      ...bindings,
      // No source or model weights remain resident between calls; TVM's pool is released on dispose.
      releaseCachedMemory() {},
      dispose() {
        lifecycle.close();
        disposeGemma4V2Runtime(owned, gpu, true, lifecycle.lost);
      }
    });
    return {
      supportsPrefixReuse: runner.supportsPrefixReuse,
      async run(state, questions, caller, usePrefixCache) {
        const combined = combineGemma4V2Signals(lifecycle.signal, caller);
        try {
          return await withGemma4V2GpuErrors(gpu, () => runner.run(state, questions, combined.signal, usePrefixCache));
        } catch (error) {
          caller.throwIfAborted();
          if (lifecycle.lost) throw lifecycle.signal.reason;
          throw error;
        } finally {
          combined.close();
        }
      },
      releaseCachedMemory() {
        if (lifecycle.lost) throw lifecycle.signal.reason;
        return runner.releaseCachedMemory();
      },
      dispose: runner.dispose.bind(runner)
    };
  } catch (error) {
    lifecycle.close();
    try {
      disposeGemma4V2Runtime(runtime, gpu, scoped, lifecycle.lost);
    } catch {
      /* Preserve the load failure. */
    }
    throw error;
  }
}

/** Create a runner only after the loader has verified the graph and binding bundle. */
export const createE4BV1TvmRunner: E4BV1RunnerFactory = async (input) => {
  const initial = await createE4BV1TvmRunnerOnce(input);
  return createResettableE4BRunner(initial, (signal) => createE4BV1TvmRunnerOnce({...input, signal}));
};

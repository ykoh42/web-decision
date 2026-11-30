import {waitForAbort} from '../assets.js';
import {WebDecisionError} from '../kev.js';

/** Acquire a device without leaking a device that arrives after cancellation. */
export async function requestE4BV1Device(gpu: GPU, signal?: AbortSignal | null): Promise<GPUDevice> {
  const adapter = await waitForAbort(() => gpu.requestAdapter({powerPreference: 'high-performance'}), signal);
  signal?.throwIfAborted();
  if (!adapter) throw new WebDecisionError('UNSUPPORTED_ENVIRONMENT', 'No WebGPU adapter is available.');
  const limits = adapter.limits;
  return waitForAbort(
    () =>
      adapter.requestDevice({
        requiredLimits: {
          maxBufferSize: limits.maxBufferSize,
          maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
          maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
          maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
          maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup
        }
      }),
    signal,
    (late) => late.destroy()
  );
}

/** Release a TVM instance that finishes instantiating after cancellation. */
export function waitForE4BV1Runtime<T extends {dispose(): void}>(
  operation: () => Promise<T>,
  signal?: AbortSignal | null
): Promise<T> {
  return waitForAbort(operation, signal, (late) => late.dispose());
}

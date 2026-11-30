// Internal single-stage adapter; it does not register or implement a complete model.
import type {DLDevice, Instance, Tensor, VirtualMachine} from '../runtime/tvm-types.js';
import {withGemma4V2Cleanup} from './gemma4-v2-cleanup.mjs';
import {loadE4BStageWeights, type E4BGraphBinding} from './gemma4-v1-e4b-bindings.mjs';

type Sources = Parameters<typeof loadE4BStageWeights>[4];
type Stage = 'project' | 'tail' | 'per_layer' | 'norm' | 'head';

/**
 * All result use must finish inside `useResult` before the TVM scope closes.
 * The caller must independently verify that the loaded WASM was built from
 * the pinned IR; the IR hash alone does not prove a WASM's provenance.
 */
export async function withE4BStage<T>(
  options: Readonly<{
    runtime: Instance;
    device: DLDevice;
    vm: VirtualMachine;
    entry: string;
    inputs: readonly Tensor[];
    description: Uint8Array;
    descriptionSha: string;
    stage: Stage;
    irSha: string;
    sources: Sources;
    signal?: AbortSignal | null;
    useResult: (value: unknown) => Promise<T>;
  }>
): Promise<T> {
  const description = options.description.slice();
  const weights = await loadE4BStageWeights(
    description,
    options.descriptionSha,
    options.stage,
    options.irSha,
    options.sources,
    options.signal
  );
  const manifest = JSON.parse(new TextDecoder().decode(description)) as Record<Stage, E4BGraphBinding[]>;
  const bindings = manifest[options.stage];
  options.signal?.throwIfAborted();
  options.runtime.beginScope();
  return withGemma4V2Cleanup(
    async () => {
      const parameters = weights.map((data, index) =>
        options.runtime
          .empty([...bindings[index]!.graph_shape], bindings[index]!.graph_dtype, options.device)
          .copyFrom(data)
      );
      options.signal?.throwIfAborted();
      const result = options.vm.getFunction(options.entry)(...options.inputs, ...parameters);
      await options.device.sync();
      options.signal?.throwIfAborted();
      return options.useResult(result);
    },
    () => options.runtime.endScope()
  );
}

import type {ModelDescription} from '../curated/types.js';

type ModelAdapterModule = Readonly<{
  loadModel(options: object, description: ModelDescription): Promise<Readonly<{dispose?: () => Promise<void>}>>;
}>;

export const APPROVED_ADAPTER_LOADERS: Readonly<Record<string, () => Promise<ModelAdapterModule>>> = Object.freeze({
  kanana: () => import('../curated/adapters/kanana.ts'),
  mapika2b: () => import('../curated/adapters/mapika2b.ts'),
  'strands-gemma4-v1': () => import('../curated/adapters/strands-gemma4-v1.ts'),
  'strands-gemma4-v1-e4b': () => import('../curated/adapters/strands-gemma4-v1-e4b.ts'),
  'strands-gemma4-v2': () => import('../curated/adapters/strands-gemma4-v2.ts'),
  'strands-gemma4-v2-e4b': () => import('../curated/adapters/strands-gemma4-v2-e4b.ts'),
  'strands-qwen35': () => import('../curated/adapters/strands-qwen35.ts')
});

import {createGemma4V2ProfileAdapter} from '../../../../packages/web-decision/src/curated/adapters/strands-gemma4-v2.mts';
import {createDecisionModelLoader} from '../../../../packages/web-decision/src/curated/load-decision-model.ts';
import {
  GEMMA4_V2_E4B_MANIFEST,
  GEMMA4_V2_E4B_MODEL,
  loadGemma4V2E4BRuntime
} from '../../../../packages/web-decision/src/strands/gemma4-v2-e4b-runtime.mts';
import {gemma4V2E4B} from '../../../../packages/web-decision/src/strands/gemma4-v2-profile.mts';

const description = Object.freeze({modelId: GEMMA4_V2_E4B_MODEL, status: 'private-test-candidate' as const});
const packaged = {base: new URL('./gemma4-e4b-v2/', import.meta.url), manifest: GEMMA4_V2_E4B_MANIFEST};
const adapter = createGemma4V2ProfileAdapter(GEMMA4_V2_E4B_MODEL, gemma4V2E4B, (options) =>
  loadGemma4V2E4BRuntime(options, packaged)
);

export const loadDecisionModel = createDecisionModelLoader({
  isModelId: (value): value is typeof GEMMA4_V2_E4B_MODEL => value === GEMMA4_V2_E4B_MODEL,
  describe: () => description,
  loaderDescription: () => description,
  loadAdapter: () => async () => adapter,
  approvedLoadOptions: {[GEMMA4_V2_E4B_MODEL]: ['maxLength']}
});

export function listModels() {
  return [description] as const;
}

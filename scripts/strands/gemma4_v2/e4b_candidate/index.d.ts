import type {
  StrandsGemma4V2DecisionModel,
  StrandsGemma4V2LoadOptions,
  StrandsGemma4V2SystemOneOptions,
  StrandsGemma4V2SystemOneRequest,
  StrandsGemma4V2SystemOneResult
} from './curated/public-types.js';

export type {
  StrandsGemma4V2Content,
  StrandsGemma4V2Question,
  StrandsGemma4V2SystemOneAnswer,
  StrandsGemma4V2SystemOneOptions,
  StrandsGemma4V2SystemOneRequest
} from './curated/public-types.js';

export type ModelId = 'strands-decider-e4b-gemma4-v2-2611';
export type LoadOptions = Omit<StrandsGemma4V2LoadOptions, 'modelId'> & Readonly<{modelId: ModelId}>;
export type ModelDescription = Readonly<{modelId: ModelId; status: 'private-test-candidate'}>;
export type SystemOneResult = Omit<StrandsGemma4V2SystemOneResult, 'model'> & Readonly<{model: ModelId}>;
export interface Model extends Omit<StrandsGemma4V2DecisionModel, 'modelId' | 'description' | 'systemOne'> {
  readonly modelId: ModelId;
  readonly description: ModelDescription;
  systemOne(
    request: StrandsGemma4V2SystemOneRequest,
    options?: StrandsGemma4V2SystemOneOptions | null
  ): Promise<SystemOneResult>;
}
export function loadDecisionModel(options: LoadOptions): Promise<Model>;
export function listModels(): readonly ModelDescription[];

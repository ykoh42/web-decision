/** Width and layer schedule shared by the converter's graph bindings and runtime. */
export type Gemma4V2Profile = Readonly<{
  repository: string;
  revision: string;
  hiddenWidth: number;
  layers: number;
  kvHeads: number;
  fullEvery: number;
  sharedFrom: number;
  localProducer: number;
  fullProducer: number;
  intermediateWidth: number;
  maxIntermediateWidth: number;
}>;

export const gemma4V2E2B = Object.freeze({
  repository: 'StrandsAgents/strands-decider-E2B-gemma4-v2-2611',
  revision: 'a5f32ea1bffe2e91c25c0c641d444e8115e28212',
  hiddenWidth: 1536,
  layers: 35,
  kvHeads: 1,
  fullEvery: 5,
  sharedFrom: 15,
  localProducer: 13,
  fullProducer: 14,
  intermediateWidth: 6144,
  maxIntermediateWidth: 12288
}) satisfies Gemma4V2Profile;

/** Development profile. Source weights and runtime evidence are required before publication. */
export const gemma4V2E4B = Object.freeze({
  repository: 'StrandsAgents/strands-decider-E4B-gemma4-v2-2611',
  revision: '1717bca732ba4ef8c8c531fbc9875fafaf858811',
  hiddenWidth: 2560,
  layers: 42,
  kvHeads: 2,
  fullEvery: 6,
  sharedFrom: 24,
  localProducer: 22,
  fullProducer: 23,
  intermediateWidth: 10240,
  maxIntermediateWidth: 10240
}) satisfies Gemma4V2Profile;

export function gemma4V2LayerPlan(profile: Gemma4V2Profile, index: number) {
  if (!Number.isInteger(index) || index < 0 || index >= profile.layers)
    throw new RangeError('Invalid Gemma 4 layer index.');
  const full = index % profile.fullEvery === profile.fullEvery - 1;
  const shared = index >= profile.sharedFrom;
  const family = (shared ? profile.sharedFrom : 0) + (full ? profile.fullEvery - 1 : 0);
  return {family, full, shared, retainKeyValues: index === (full ? profile.fullProducer : profile.localProducer)};
}

export function gemma4V2GraphFamilies(profile: Gemma4V2Profile) {
  const full = profile.fullEvery - 1;
  return [0, full, profile.sharedFrom, profile.sharedFrom + full];
}

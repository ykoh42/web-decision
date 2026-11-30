import {
  createGemma4V1Session,
  resolveGemma4V1ServingOptions,
  type Gemma4V1OwnedRunner,
  type Gemma4V1ServingOptions
} from './gemma4-v1-session.mjs';

export const STRANDS_GEMMA4_V1_E4B_MODEL = 'strands-decider-e4b-gemma4-v1-2610';
export const STRANDS_GEMMA4_V1_E4B_CONTEXT = 4096;

// Strands E4B v1 revision 1344d44397c457f3be34b8ff15c593b41248c6bf
// strands_decider_config.json SHA-256 f2620549fc4f6533f58bef44de2e3d7a5d503b3d590f291965c7560006bd028b
const model = {
  id: STRANDS_GEMMA4_V1_E4B_MODEL,
  decision: {
    temperatureByKind: {
      choice: 0.7748214534681725,
      noul: 0.5918812505034553,
      score: 0.8629556148274228
    },
    ordinalSmoothing: 0.1
  }
};

export interface Gemma4V1E4BOwnedRunner extends Gemma4V1OwnedRunner {
  readonly supportsPrefixReuse: boolean;
}

/** Apply the pinned E4B v1 serving contract, counting repeated prefixes for a full-forward decoder. */
export function createGemma4V1E4BSession(
  tokenizer: unknown,
  runner: Gemma4V1E4BOwnedRunner,
  options?: Gemma4V1ServingOptions
) {
  const policy = resolveGemma4V1ServingOptions({maxLength: STRANDS_GEMMA4_V1_E4B_CONTEXT, ...options});
  const usePrefixCache = policy.usePrefixCache && runner.supportsPrefixReuse === true;
  return createGemma4V1Session(tokenizer, runner, {...policy, usePrefixCache}, model);
}

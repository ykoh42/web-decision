import {loadPackagedGemma4V2E4B} from '../../strands/gemma4-v2-e4b-packaged.mjs';
import {GEMMA4_V2_E4B_MODEL} from '../../strands/gemma4-v2-e4b-runtime.mjs';
import {gemma4V2E4B} from '../../strands/gemma4-v2-profile.mjs';
import {createGemma4V2ProfileAdapter} from './strands-gemma4-v2.mjs';

export const {loadModel} = createGemma4V2ProfileAdapter(GEMMA4_V2_E4B_MODEL, gemma4V2E4B, loadPackagedGemma4V2E4B);

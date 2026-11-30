import {createE4BV1Adapter} from '../../strands/gemma4-v1-e4b-adapter.mjs';
import {loadPackagedE4BV1} from '../../strands/gemma4-v1-e4b-packaged.mjs';

// Catalog generation includes this adapter only after its model has verified provenance.
export const {loadModel} = createE4BV1Adapter(loadPackagedE4BV1);

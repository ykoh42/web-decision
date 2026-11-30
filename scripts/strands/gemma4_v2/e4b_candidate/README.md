# Historical private Strands Gemma 4 E4B v2 package

E4B v2 is now in the public catalog. For current usage, see the [package README](../../../../packages/web-decision/README.md). The private candidate commands below describe the [source at `39377d7`](https://github.com/ykoh42/web-decision/blob/39377d7ad21df360f5b0c46c66cbbdc2c7d73cd7/scripts/strands/gemma4_v2/e4b_candidate/README.md), before public catalog admission.

This package exercises the curated loader with the E4B profile and verified direct TVM WebGPU artifacts. Its npm version is `0.0.0-gemma4-e4b-v2-private-test` and its metadata sets `private: true`. At that source revision, the public catalog had no E4B v2 entry.

Build from the repository root with the pinned Apache TVM web source and locked npm dependencies present. Pass the deployment directory produced by `build_e4b_artifacts.py` for the pinned Strands revision `1717bca732ba4ef8c8c531fbc9875fafaf858811`.

```sh
node --import tsx scripts/strands/gemma4_v2/e4b_candidate/build.mts "$deployment"
node --import tsx scripts/strands/gemma4_v2/e4b_candidate/verify.mts "$report" "$upstream_static_files"
```

The builder prints the installed archive identity and saves `report.json` beside the archive. It verifies the pinned deployment manifest and all nine members, checks that installation matches the archive, and records the source revision and working tree state. The deployment contains graphs, bindings, RoPE data, scoring data, inventory, and notices. Checkpoint weights are read in verified ranges from the pinned upstream revision.

The CPU verification checks the archive, a corrupt graph's rejection, strict TypeScript consumption, and the installed loader's E4B assets. A mock adapter stops the loader before device creation or checkpoint downloads. The existing E4B runtime tests cover offline preparation and recovery with bounded mock ranges. At the time, public catalog admission required real inference, source comparison, and offline evidence on the exact candidate. The report records `releaseApproved: false`.

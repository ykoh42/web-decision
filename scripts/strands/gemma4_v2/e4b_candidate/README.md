# Private Strands Gemma 4 E4B v2 package

This package exercises the curated loader with the E4B profile and verified direct TVM WebGPU artifacts. Its npm version is `0.0.0-gemma4-e4b-v2-private-test` and its metadata sets `private: true`. The public catalog has no E4B v2 entry.

Build from the repository root with the pinned Apache TVM web source and locked npm dependencies present. Pass the deployment directory produced by `build_e4b_artifacts.py` for the pinned Strands revision `1717bca732ba4ef8c8c531fbc9875fafaf858811`.

```sh
node --import tsx scripts/strands/gemma4_v2/e4b_candidate/build.mts "$deployment"
node --import tsx scripts/strands/gemma4_v2/e4b_candidate/verify.mts "$report" "$upstream_static_files"
```

The builder prints the installed archive identity and saves `report.json` beside the archive. It verifies the pinned deployment manifest and all nine members, checks that installation matches the archive, and records the source revision and working tree state. The deployment contains graphs, bindings, RoPE data, scoring data, inventory, and notices. Checkpoint weights are read in verified ranges from the pinned upstream revision.

The CPU verification checks the archive, a corrupt graph's rejection, strict TypeScript consumption, and the installed loader's E4B assets. A mock adapter stops the loader before device creation or checkpoint downloads. The existing E4B runtime tests cover offline preparation and recovery with bounded mock ranges. Public catalog admission requires real inference, source comparison, and offline evidence on the exact candidate. The report records `releaseApproved: false`.

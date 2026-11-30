# Historical Qwen3.5 TVM candidate

Qwen3.5 is now in the public catalog. For current usage, see the [package README](../../../packages/web-decision/README.md). The private candidate commands below describe the [pending source at `72726f8`](https://github.com/ykoh42/web-decision/blob/72726f8b13f2bdbc471e85e75ef57cce78866905/scripts/strands/qwen35/CANDIDATE-PACKAGE.md); the candidate builder requires pending provenance and does not run against the current verified catalog.

At that source revision, the pending `strands-decider-2b-qwen3.5-v1-2610` model had a private npm archive for exact-package browser tests. Its assets are pinned to the Strands checkpoint, the Qwen base, and the reproduced text and vision WASM files.

## Rebuild the graphs

Use the pinned Apache TVM checkout and Emscripten SDK under `.toolchains`. The compiler checks their Git revisions and builds from the hash-pinned TVMScript inputs in `compiler-inputs`.

```sh
uv sync --locked --project scripts/strands/qwen35/build-env
output=$(mktemp -d)
python=scripts/strands/qwen35/build-env/.venv/bin/python
PYTHONHASHSEED=0 TVM_NUM_THREADS=1 "$python" scripts/strands/qwen35/build_gdn_prefix_candidate.py \
  --precision fp32 --output-dir "$output/text"
PYTHONHASHSEED=0 TVM_NUM_THREADS=1 "$python" scripts/strands/qwen35/build_fp32_vision_webgpu.py \
  --output-dir "$output/vision"
cmp "$output/text/qwen35-gdn-prefix-fp32-candidate.wasm" \
  packages/web-decision/assets/qwen35/r19/qwen35-text-pointer.webgpu.wasm
cmp "$output/vision/qwen35-dynamic-vision.webgpu.wasm" \
  packages/web-decision/assets/qwen35/vision/qwen35-dynamic-vision.webgpu.wasm
```

## Test the exact install

The historical builder packed and installed a private npm archive in an empty directory outside the checkout. Its M4 Pro test was designed to cover source parity, text and image limits, and offline cache reuse.

```sh
candidate=$(mktemp -d)
harness_root=$(mktemp -d)
node --import tsx scripts/strands/qwen35/build_candidate_package.mts --output-dir "$candidate"
node --import tsx scripts/strands/qwen35/stage_release_harness.mts --output-dir "$harness_root/assets"
archive="$candidate/pack/web-decision-0.0.0-qwen35-candidate.tgz"
installed="$candidate/consumer/node_modules/web-decision"
WEB_DECISION_QWEN35_RELEASE_GPU=1 \
WEB_DECISION_REAL_GPU=1 \
WEB_DECISION_BROWSER_NAME=chromium \
WEB_DECISION_BROWSER_CHANNEL=chromium \
WEB_DECISION_QWEN35_BUILD_ARTIFACT_ROOT="$harness_root/assets" \
WEB_DECISION_PUBLIC_ASSET_ROOT="$harness_root/assets" \
WEB_DECISION_RELEASE_ARCHIVE="$archive" \
WEB_DECISION_INSTALLED_PACKAGE="$installed" \
WEB_DECISION_INSTALLED_BUNDLE="$installed/dist/index.js" \
WEB_DECISION_QWEN35_REPORT="$candidate/browser-evidence.json" \
pnpm test:browser:strands-qwen2
```

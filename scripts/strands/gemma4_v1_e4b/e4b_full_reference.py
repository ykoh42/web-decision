"""Capture a full pinned upstream E4B v1 System One engine reference.

This runs the original engine, not the streamed layer diagnostic. It does not run TVM.
Supply separate fresh output files for separate devices or prefix-cache settings.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

MODEL_REVISION = "1344d44397c457f3be34b8ff15c593b41248c6bf"
BASE_REVISION = "ee0ef6023621cff504d758262d4e04895a5af4a2"
UPSTREAM_REVISION = "c3c845782095b31d438963ac2afcdfe41b49f757"
BASE_MODEL = "google/gemma-4-E4B-it"
PINS = {
    "head.safetensors": "609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113",
    "lora/adapter_model.safetensors": "0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944",
    "lora/adapter_config.json": "0b9bf880b630441245e20eed71afb8a243cee13d7f0b7022c9e0d77bb267b7bc",
    "tokenizer.json": "30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd",
    "tokenizer_config.json": "3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999",
    "strands_decider_config.json": "f2620549fc4f6533f58bef44de2e3d7a5d503b3d590f291965c7560006bd028b",
    "provenance.json": "cdefa4542cb39beaac581585cc33d41d930fe2f4ed2608752540540926ee89f5",
}
BASE_SHA256 = "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
BASE_CONFIG_SHA256 = "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4"
EXPECTED_VERSIONS = {"torch": "2.8.0", "transformers": "5.22.2", "peft": "0.21.0"}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_assets(checkpoint, base):
    actual = {}
    for name, expected in PINS.items():
        actual[name] = sha256(checkpoint / name)
        if actual[name] != expected:
            raise ValueError(f"Unexpected E4B v1 checkpoint file: {name}")
    for name, expected in {
        "model.safetensors": BASE_SHA256,
        "config.json": BASE_CONFIG_SHA256,
    }.items():
        actual[f"base/{name}"] = sha256(base / name)
        if actual[f"base/{name}"] != expected:
            raise ValueError(f"Unexpected E4B v1 base file: {name}")
    return actual


def verify_source(root):
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, env=env
        ).strip()

    if git("rev-parse", "HEAD") != UPSTREAM_REVISION or git("status", "--porcelain"):
        raise ValueError(
            "Upstream Strands checkout must match the clean pinned revision"
        )


def select_cases(raw, names):
    cases = json.loads(raw)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty list of reference requests")
    labels = [case["name"] for case in cases]
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate reference request name")
    missing = set(names) - set(labels)
    if missing:
        raise ValueError(f"Unknown reference requests: {sorted(missing)}")
    return [case for case in cases if not names or case["name"] in names]


def verify_versions(actual):
    for name, expected in EXPECTED_VERSIONS.items():
        if actual.get(name) != expected:
            raise ValueError(f"Unexpected {name} version: {actual.get(name)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps"),
        required=True,
        help="The upstream CPU engine upcasts the torso to FP32 and needs more than 28 GiB for its weights alone.",
    )
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--max-batch-tokens", type=int)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    for name in ("max_length", "max_batch", "max_batch_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} must be positive")
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace reference output: {args.output}")
    verify_source(args.upstream)
    cases_bytes = args.requests.read_bytes()
    cases = select_cases(cases_bytes, args.case)
    assets = verify_assets(args.checkpoint, args.base)
    # Prevent model resolution from silently fetching a different upstream revision.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.upstream / "src"))
    import peft
    import pydantic
    import tokenizers
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from strands_decider.infer import EngineConfig, SystemOneEngine
    from strands_decider.modeling import StrandsDeciderModel
    from strands_decider.schema import SystemOneRequest

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "pydantic": pydantic.__version__,
        "tokenizers": tokenizers.__version__,
    }
    verify_versions(versions)
    cached = Path(
        snapshot_download(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    )
    for name in ("model.safetensors", "config.json"):
        if not os.path.samefile(cached / name, args.base / name):
            raise ValueError(f"Upstream would load a different base file: {name}")
    with torch.inference_mode():
        model = StrandsDeciderModel.load(
            str(args.checkpoint), device_map="cpu", attn_implementation="eager"
        )
        if model.config.base_revision != BASE_REVISION:
            raise ValueError("Original engine did not pin the expected base revision")
        if args.max_length is not None:
            model.config.max_length = args.max_length
        engine = SystemOneEngine(
            model,
            EngineConfig(
                device=args.device,
                use_prefix_cache=not args.no_prefix_cache,
                max_batch=args.max_batch,
                max_batch_tokens=args.max_batch_tokens,
            ),
        )
        dtype = str(next(model.torso.parameters()).dtype)
        results = []
        for case in cases:
            request = SystemOneRequest.model_validate(case["request"])
            response = engine.evaluate(request).model_dump()
            request_bytes = json.dumps(
                case["request"], ensure_ascii=False, separators=(",", ":")
            ).encode()
            results.append(
                {
                    "name": case["name"],
                    "request": case["request"],
                    "requestSha256": hashlib.sha256(request_bytes).hexdigest(),
                    "response": response,
                }
            )
            print(json.dumps({"completed": case["name"]}), flush=True)
    evidence = {
        "status": "completed-pinned-original",
        "scope": "original-full-engine",
        "checkpointRevision": MODEL_REVISION,
        "baseRevision": BASE_REVISION,
        "upstreamRevision": UPSTREAM_REVISION,
        "sha256": assets,
        "requestsSha256": hashlib.sha256(cases_bytes).hexdigest(),
        "device": args.device,
        "torsoDtype": dtype,
        "usePrefixCache": not args.no_prefix_cache,
        "maxLength": model.config.max_length,
        "maxBatch": args.max_batch,
        "maxBatchTokens": args.max_batch_tokens,
        "versions": versions,
        "cases": results,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()

"""Bind one dynamic E4B per-layer input graph to exact checkpoint slices."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from build_layer_bindings import expected_bytes
from per_layer_input import HIDDEN, TEXT, WIDTH, load_per_layer_stage
from safetensors import safe_open
from tiled_layer import CONFIG_PINS, import_stage, verify_file
from transformers import AutoConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite bindings")
    verify_file(args.base / "config.json", CONFIG_PINS["config.json"])
    config = AutoConfig.from_pretrained(args.base, local_files_only=True).text_config
    checkpoint = args.base / "model.safetensors"
    stage = load_per_layer_stage(checkpoint, args.layer, config.rms_norm_eps)
    hidden = torch.zeros(1, 3, HIDDEN, dtype=torch.bfloat16)
    identity = torch.zeros(1, 3, WIDTH, dtype=torch.bfloat16)
    module, weights = import_stage(stage, (hidden, identity))
    names = [str(value) for value in module["main"].params[2:]]
    if len(names) != len(weights):
        raise ValueError("Per-layer graph parameter count mismatch")
    byte_length = WIDTH * HIDDEN * 2
    bindings = []
    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        originals = {
            "p_projection": (
                TEXT + "per_layer_model_projection.weight",
                source.get_slice(TEXT + "per_layer_model_projection.weight")[
                    args.layer * WIDTH : (args.layer + 1) * WIDTH
                ],
                {"offset": args.layer * byte_length, "length": byte_length},
            ),
            "p_norm_weight": (
                TEXT + "per_layer_projection_norm.weight",
                source.get_tensor(TEXT + "per_layer_projection_norm.weight"),
                None,
            ),
        }
        for name, weight in zip(names, weights, strict=True):
            tensor, original, portion = originals[name]
            raw = expected_bytes(original)
            if raw != weight.numpy().tobytes():
                raise ValueError(f"Per-layer graph weight differs from source: {name}")
            binding = {
                "argument": name,
                "source": "base",
                "tensor": tensor,
                "source_shape": list(original.shape),
                "source_dtype": str(original.dtype),
                "graph_shape": list(weight.shape),
                "graph_dtype": str(weight.dtype),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if portion is not None:
                binding["source_slice"] = portion
            bindings.append(binding)
    result = {
        "layer": args.layer,
        "per_layer_ir_sha256": hashlib.sha256(module.script().encode()).hexdigest(),
        "per_layer": bindings,
        "base_full_sha_verified_this_run": False,
        "scope": "experimental binding; full base hash and GPU verification required",
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {"status": "complete", "layer": args.layer, "parameters": len(bindings)}
        )
    )


if __name__ == "__main__":
    main()

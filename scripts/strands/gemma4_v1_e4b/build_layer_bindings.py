"""Derive native TVM parameter bindings from a real E4B v1 layer export.

This emits an experimental binding description, not a published graph or pin.
Each recorded parameter is checked byte-for-byte against the original checkpoint.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tiled_layer import (
    BASE_SHA256,
    AttentionTail,
    ProjectQkv,
    import_stage,
    load_layer,
    verify_file,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding


def source_name(attribute, layer):
    if attribute.startswith("norm."):
        attribute = "input_layernorm." + attribute.removeprefix("norm.")
    elif attribute.startswith("attention."):
        attribute = "self_attn." + attribute.removeprefix("attention.")
    elif attribute.startswith("block."):
        attribute = attribute.removeprefix("block.")
    else:
        raise ValueError(f"Unknown E4B graph parameter: {attribute}")
    if ".lora_A.default.weight" in attribute or ".lora_B.default.weight" in attribute:
        attribute = attribute.replace(".default.weight", ".weight")
        return "adapter", f"base_model.model.layers.{layer}.{attribute}"
    attribute = attribute.replace(".base_layer.weight", ".weight")
    return "base", f"model.language_model.layers.{layer}.{attribute}"


def candidates(stage):
    result = {}
    for name, value in stage.state_dict().items():
        key = "p_" + name.lower().replace(".", "_")
        if key in result:
            raise ValueError(f"Ambiguous graph argument: {key}")
        result[key] = (name, value)
    return result


def expected_bytes(value):
    if value.dtype == torch.bfloat16:
        raw = value.detach().contiguous().view(torch.uint16).numpy().tobytes()
        return raw + (b"\0\0" if len(raw) % 4 else b"")
    if value.dtype == torch.float32:
        return value.detach().contiguous().numpy().tobytes()
    raise ValueError(f"Unexpected parameter dtype: {value.dtype}")


def bindings(stage, inputs, layer, base, adapter):
    module, weights = import_stage(stage, inputs)
    graph_ir_sha256 = hashlib.sha256(module.script().encode()).hexdigest()
    names = [str(var) for var in module["main"].params[len(inputs) :]]
    if len(names) != len(weights):
        raise ValueError("TVM graph argument count differs from detached weights")
    available = candidates(stage)
    result = []
    with (
        safe_open(base, framework="pt", device="cpu") as base_file,
        safe_open(adapter, framework="pt", device="cpu") as adapter_file,
    ):
        files = {"base": base_file, "adapter": adapter_file}
        for name, weight in zip(names, weights, strict=True):
            attribute, local = available[name]
            kind, original = source_name(attribute, layer)
            source = files[kind].get_tensor(original)
            expected = expected_bytes(source)
            if (
                expected != expected_bytes(local)
                or expected != weight.numpy().tobytes()
            ):
                raise ValueError(f"Graph parameter differs from original: {name}")
            result.append(
                {
                    "argument": name,
                    "source": kind,
                    "tensor": original,
                    "source_shape": list(source.shape),
                    "source_dtype": str(source.dtype),
                    "graph_shape": list(weight.shape),
                    "graph_dtype": str(weight.dtype),
                    "sha256": hashlib.sha256(expected).hexdigest(),
                }
            )
    return graph_ir_sha256, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("layer", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-full-base", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite bindings")
    torch.set_num_threads(2)
    if args.verify_full_base:
        verify_file(args.base / "model.safetensors", BASE_SHA256)
    config, model = load_layer(args.base, args.checkpoint / "lora", args.layer)
    block = model.get_base_model()
    hidden = torch.zeros(1, 3, 2560, dtype=torch.bfloat16)
    per_layer = torch.zeros(1, 3, 256, dtype=torch.bfloat16)
    cosine, sine = Gemma4TextRotaryEmbedding(config)(
        hidden, torch.arange(3).unsqueeze(0), layer_type=block.self_attn.layer_type
    )
    attended = torch.zeros(1, 3, 8, block.self_attn.head_dim, dtype=torch.bfloat16)
    base = args.base / "model.safetensors"
    adapter = args.checkpoint / "lora" / "adapter_model.safetensors"
    project_sha, project = bindings(
        ProjectQkv(block), (hidden, cosine, sine), args.layer, base, adapter
    )
    tail_sha, tail = bindings(
        AttentionTail(block), (hidden, per_layer, attended), args.layer, base, adapter
    )
    result = {
        "layer": args.layer,
        "base_full_sha_verified_this_run": args.verify_full_base,
        "attention_type": block.self_attn.layer_type,
        "shared_kv": bool(block.self_attn.is_kv_shared_layer),
        "project_ir_sha256": project_sha,
        "tail_ir_sha256": tail_sha,
        "project": project,
        "tail": tail,
        "scope": "experimental detached TVM graph arguments; not a published artifact",
    }
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(
        json.dumps(
            {
                "status": "complete",
                "layer": args.layer,
                "project": len(result["project"]),
                "tail": len(result["tail"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

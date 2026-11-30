"""Build the E4B final norm graph and bind its exact original tensor."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import tvm
from build_layer_bindings import expected_bytes
from per_layer_input import HIDDEN, TEXT
from safetensors import safe_open
from tiled_layer import CONFIG_PINS, import_stage, verify_file
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from tvm import relax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite final norm evidence")
    verify_file(args.base / "config.json", CONFIG_PINS["config.json"])
    config = AutoConfig.from_pretrained(args.base, local_files_only=True).text_config
    norm = Gemma4RMSNorm(HIDDEN, eps=config.rms_norm_eps).bfloat16().eval()
    with safe_open(
        str(args.base / "model.safetensors"), framework="pt", device="cpu"
    ) as file:
        original = file.get_tensor(TEXT + "norm.weight")
    norm.load_state_dict({"weight": original})
    module, weights = import_stage(
        norm, (torch.zeros(1, 3, HIDDEN, dtype=torch.bfloat16),)
    )
    names = [str(value) for value in module["main"].params[1:]]
    if names != ["p_weight"] or len(weights) != 1:
        raise ValueError("Unexpected E4B final norm graph parameters")
    raw = expected_bytes(original)
    if weights[0].numpy().tobytes() != raw:
        raise ValueError("E4B final norm graph parameter differs from source")
    target = tvm.target.Target("webgpu", host="llvm")
    with tvm.transform.PassContext(disabled_pass=["StaticPlanBlockMemory", "FuseOps"]):
        executable = relax.build(module, target=target)
    shaders = [
        shader.inspect_source()
        for host in executable.mod.imports
        for shader in host.imports
        if shader.kind == "webgpu"
    ]
    if not shaders or any(not shader for shader in shaders):
        raise ValueError("No final norm WebGPU shader")
    args.output.mkdir()
    for index, shader in enumerate(shaders):
        (args.output / f"shader-{index}.wgsl").write_text(shader)
    binding = {
        "argument": "p_weight",
        "source": "base",
        "tensor": TEXT + "norm.weight",
        "source_shape": list(original.shape),
        "source_dtype": str(original.dtype),
        "graph_shape": list(weights[0].shape),
        "graph_dtype": str(weights[0].dtype),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    report = {
        "status": "complete",
        "norm_ir_sha256": hashlib.sha256(module.script().encode()).hexdigest(),
        "norm": [binding],
        "shader_sha256": [
            hashlib.sha256(shader.encode()).hexdigest() for shader in shaders
        ],
        "scope": "CPU compilation and exact source binding; not browser or GPU inference",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

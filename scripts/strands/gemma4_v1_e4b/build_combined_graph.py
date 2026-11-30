"""Assemble native E4B v1 graph families without publishing model assets."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import tvm
from canonical_shape_stores import canonical_stores
from per_layer_input import HIDDEN, WIDTH, WordInput, load_per_layer_stage
from pointer_head import load_head, lower_head
from query_tiled_attention import lower_attention_tile
from rotary_input import RotaryInput, lower_rotary
from safetensors import safe_open
from tile_slice_ir import build_concat, build_kv_concat, build_query, build_rows
from tiled_layer import (
    CONFIG_PINS,
    AttentionTail,
    ProjectQkv,
    import_stage,
    load_layer,
    verify_file,
)
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextRotaryEmbedding,
)
from tvm import relax


def linker():
    path = Path(__file__).resolve().parent.parent / "gemma4_v2" / "build_model_tvm.py"
    spec = importlib.util.spec_from_file_location("gemma4_v2_builder", path)
    if spec is None or spec.loader is None:
        raise ImportError("Gemma native graph linker unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.link_modules


def compile_wasm(module, destination, tvm_source, emsdk, stabilize):
    build_path = Path(__file__).resolve().parent.parent / "qwen35"
    sys.path.insert(0, str(build_path))
    from qwen35_tvm_build import (
        export_tvmjs,
        verify_emsdk_checkout,
        verify_tvm_checkout,
    )

    def runtime_hashes():
        result = {}
        for name in ("wasm_runtime.bc", "tvmjs_support.bc", "webgpu_runtime.bc"):
            with (tvm_source / "web/dist/wasm" / name).open("rb") as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        return result

    revision = verify_tvm_checkout(tvm_source)
    emsdk_revision = verify_emsdk_checkout(emsdk)
    before = runtime_hashes()
    target = tvm.target.Target(
        "webgpu", host={"kind": "llvm", "mtriple": "wasm32-unknown-unknown-wasm"}
    )
    default = relax.get_default_pipeline(target)
    if stabilize:
        from stable_shape_helpers import stable_helpers

        normalize = stable_helpers
    else:
        normalize = canonical_stores

    @tvm.transform.module_pass(opt_level=0)
    def pipeline(graph, _context):
        return normalize(default(graph))

    with tvm.transform.PassContext(disabled_pass=["StaticPlanBlockMemory", "FuseOps"]):
        executable = relax.build(module, target=target, relax_pipeline=pipeline)
    previous = os.environ.get("EM_CACHE")
    with tempfile.TemporaryDirectory(
        prefix="e4b-combined-cache-", dir=str(Path(tempfile.gettempdir()).resolve())
    ) as cache:
        os.environ["EM_CACHE"] = cache
        try:
            compiler = export_tvmjs(executable, destination, emsdk, tvm_source)
        finally:
            if previous is None:
                del os.environ["EM_CACHE"]
            else:
                os.environ["EM_CACHE"] = previous
    verify_tvm_checkout(tvm_source)
    libs = runtime_hashes()
    if libs != before:
        raise ValueError("TVM runtime inputs changed during WASM build")
    return {
        "wasm_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "tvm_revision": revision,
        "emsdk_revision": emsdk_revision,
        "emcc_version": compiler,
        "runtime_file_sha256": libs,
        "stable_shape_helpers": stabilize,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wasm", action="store_true")
    parser.add_argument("--stable-shapes", action="store_true")
    parser.add_argument("--tvm-source", type=Path)
    parser.add_argument("--emsdk", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite combined graph")
    if args.wasm and (not args.tvm_source or not args.emsdk):
        raise ValueError("WASM compilation needs pinned TVM and Emscripten checkouts")
    torch.set_num_threads(2)
    verify_file(args.base / "config.json", CONFIG_PINS["config.json"])
    config = AutoConfig.from_pretrained(args.base, local_files_only=True).text_config
    hidden = torch.zeros(1, 3, HIDDEN, dtype=torch.bfloat16)
    identity = torch.zeros(1, 3, WIDTH, dtype=torch.bfloat16)
    modules = []
    source_hashes = {}

    def add(name, module):
        modules.append((name, module))
        source_hashes[name] = hashlib.sha256(module.script().encode()).hexdigest()
        print(json.dumps({"stage": name, "ir_sha256": source_hashes[name]}), flush=True)

    for index in (0, 5, 24, 29):
        config, model = load_layer(args.base, args.checkpoint / "lora", index)
        block = model.get_base_model()
        cosine, sine = Gemma4TextRotaryEmbedding(config)(
            hidden, torch.arange(3).unsqueeze(0), layer_type=block.self_attn.layer_type
        )
        attended = torch.zeros(1, 3, 8, block.self_attn.head_dim, dtype=torch.bfloat16)
        project, project_weights = import_stage(
            ProjectQkv(block), (hidden, cosine, sine)
        )
        tail, tail_weights = import_stage(
            AttentionTail(block), (hidden, identity, attended)
        )
        add(f"project{index}", project)
        add(f"tail{index}", tail)
        del project_weights, tail_weights, project, tail, model, block
        gc.collect()
    for sliding, width in ((True, 256), (False, 512)):
        family = "sliding" if sliding else "full"
        add(f"attention_{family}", lower_attention_tile(sliding, width))
        add(f"kv_concat_{family}", build_kv_concat(width))
        add(f"query_slice_{family}", build_query(width))
        add(
            f"rotary_{family}",
            lower_rotary(RotaryInput(config, family + "_attention"))[0],
        )
    add("hidden_slice", build_rows(HIDDEN))
    add("per_slice", build_rows(WIDTH))
    add("concat", build_concat())
    add("word", import_stage(WordInput().eval(), (hidden,))[0])
    per = load_per_layer_stage(args.base / "model.safetensors", 0, config.rms_norm_eps)
    add("per_layer", import_stage(per, (hidden, identity))[0])
    del per
    gc.collect()
    norm = Gemma4RMSNorm(HIDDEN, eps=config.rms_norm_eps).bfloat16().eval()
    with safe_open(
        str(args.base / "model.safetensors"), framework="pt", device="cpu"
    ) as source:
        norm.load_state_dict(
            {"weight": source.get_tensor("model.language_model.norm.weight")}
        )
    add("norm", import_stage(norm, (hidden,))[0])
    add("head", lower_head(load_head(args.checkpoint / "head.safetensors"))[0])
    combined = linker()(modules)
    args.output.mkdir()
    script = combined.script().encode()
    (args.output / "combined.ir").write_bytes(script)
    report = {
        "status": "complete",
        "functions": len(combined.functions),
        "stage_ir_sha256": source_hashes,
        "combined_ir_sha256": hashlib.sha256(script).hexdigest(),
        "scope": "detached native TVM IR only; no browser artifact or GPU inference",
    }
    if args.wasm:
        report["wasm"] = compile_wasm(
            combined,
            args.output / "graph.wasm",
            args.tvm_source,
            args.emsdk,
            args.stable_shapes,
        )
        report["scope"] = (
            "diagnostic native WASM compilation only; no browser or GPU inference"
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

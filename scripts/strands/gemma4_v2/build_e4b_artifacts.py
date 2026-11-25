"""Build a private E4B deployment from the exact pinned Strands checkpoint."""

import argparse
import gc
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
import tvm
import vision_graphs
from build_model_tvm import ROOT, link_modules, verify_build_environment
from concat_ir import build as build_concat
from decoder_family_ir import load_layer
from image_embedding_ir import build_image_embedding_ir
from model_partition import partition_model
from per_layer_ir import build_per_layer_ir
from prepare_e4b_conversion_subset import open_verified_subset
from prepare_e4b_source import FILE_PINS, REPOSITORY, REVISION, prepare
from query_families import (
    SHARED_PACKED,
    UNSHARED_PACKED,
    build_kv,
    build_query,
    prepare_weights,
)
from query_rope_slice import build as build_query_rope_slice
from readout_ir import build as build_readout
from rotary_ir import build as build_rotary
from safetensors import safe_open
from slice_ir import build as build_slice
from split_layers import Tail
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
from transpose_reuse_ir import tail, unpack_transpose
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program
from webgpu_grid import guard_model_grids
from word_embedding_ir import build as build_word

WIDTH = 2560
LAYERS = 42
FAMILIES = (0, 5, 24, 29)
SCORING_SHA256 = "8b83f86360da8d21ad9ebbfa993d6cab4f0d6280a606947b1fc1f9cdffe3760d"
SCORING_BYTES = 747544


def family_for(index):
    return (24 if index >= 24 else 0) + (5 if index % 6 == 5 else 0)


def metadata(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def put_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n")


def make_family(checkpoint, index):
    _, block, scale, shared = load_layer(checkpoint, index)
    head = block.self_attn.head_dim
    dim = torch.export.Dim("chunk", min=1)
    hidden = torch.zeros((1, 7, WIDTH))
    per_layer = torch.zeros((1, 7, 256))
    program = torch.export.export(
        Tail(block).eval(),
        (hidden, per_layer, scale),
        dynamic_shapes=({1: dim}, {1: dim}, None),
        strict=False,
    )
    tail_names = tuple(name for name, _ in program.named_parameters())
    if len(tail_names) != 8:
        raise ValueError("Unexpected E4B tail parameter order")
    original = from_exported_program(
        program, keep_params_as_input=True, unwrap_unit_return_tuple=True
    )
    _, params = relax.frontend.detach_params(original)
    packed = SHARED_PACKED if shared else UNSHARED_PACKED
    state = block.state_dict()
    abi = [(name, list(state[name].shape)) for name in (*packed, *tail_names)]
    optimized = partition_model(tail(block, hidden, per_layer, scale)[0], "main")
    modules = [
        (f"split{index}unpack_t", unpack_transpose(params["main"])),
        (f"split{index}optimized_tail", optimized),
        (f"query{index}_chunk", build_query(block, head)),
        (f"query{index}_weights", prepare_weights(block, shared)),
    ]
    if not shared:
        modules.append((f"query{index}_kv", build_kv(block, head)))
    return modules, abi


def make_decoder_bindings(inventory, families):
    layers = []
    for index in range(LAYERS):
        family = family_for(index)
        prefix = f"model.language_model.layers.{index}."
        parameters = []
        for suffix, shape in families[family]:
            name = prefix + suffix
            tensor = inventory["tensors"][name]
            if (
                tensor["dtype"] != "BF16"
                or tensor["shape"] != shape
                or tensor["length"] % 4
            ):
                raise ValueError(f"Unexpected E4B decoder tensor {name}")
            parameters.append(
                dict(
                    name=name,
                    shape=shape,
                    dtype="BF16",
                    bytes=tensor["length"],
                    packedWords=tensor["length"] // 4,
                )
            )
        scalar = prefix + "layer_scalar"
        tensor = inventory["tensors"][scalar]
        if tensor["shape"] != [1] or tensor["dtype"] != "BF16" or tensor["length"] != 2:
            raise ValueError(f"Unexpected E4B decoder tensor {scalar}")
        layers.append(
            dict(layer=index, family=family, scalar=scalar, parameters=parameters)
        )
    return layers


def make_vision_bindings(checkpoint, inventory):
    expected = vision_graphs.manifest()
    with safe_open(checkpoint / "model.safetensors", framework="pt") as source:

        def bindings(parameters):
            result = []
            for item in parameters:
                name = item["name"]
                shape = (
                    [WIDTH, 768]
                    if name.startswith("model.embed_vision.")
                    else item["shape"]
                )
                tensor = source.get_tensor(name)
                if (
                    list(tensor.shape) != shape
                    or tensor.dtype != torch.bfloat16
                    or inventory["tensors"][name]["shape"] != shape
                ):
                    raise ValueError(f"Unexpected E4B vision tensor {name}")
                digest = hashlib.sha256(tensor.float().numpy().tobytes()).hexdigest()
                result.append(
                    dict(name=name, shape=shape, dtype="BF16", float32Sha256=digest)
                )
            return result

        return {
            "patch": bindings(expected["patch"]),
            "layers": [
                dict(layer=row["layer"], parameters=bindings(row["parameters"]))
                for row in expected["layers"]
            ],
            "projection": bindings(expected["projection"]),
        }


def make_modules(checkpoint, inventory):
    modules = [
        ("word", build_word(WIDTH)),
        ("rope", build_rotary()),
        ("ple", partition_model(build_per_layer_ir(checkpoint), "float_main")),
        (
            "readout",
            build_readout(
                checkpoint, np.zeros((1, 7, WIDTH), np.float32), host_readout=True
            )[0],
        ),
        ("split_slice", build_slice(WIDTH)),
        ("split_concat", build_concat(WIDTH)),
        ("image_insert", build_image_embedding_ir(width=WIDTH)),
    ]
    families = {}
    for family in FAMILIES:
        graphs, families[family] = make_family(checkpoint, family)
        modules.extend(graphs)
        gc.collect()
    for width in (256, 512):
        modules.append((f"query_rope{width}", build_query_rope_slice(width)))
    vision = make_vision_bindings(checkpoint, inventory)
    for name, graph in (
        ("vision_patch", vision_graphs.build_patch_ir(checkpoint, vision)[0]),
        ("vision_encoder", vision_graphs.build_encoder_ir(checkpoint, vision)[0]),
        ("vision_pool", vision_graphs.build_pool_ir()[0]),
        (
            "vision_projection",
            partition_model(
                vision_graphs.build_projection_ir(checkpoint, vision)[0], "main"
            ),
        ),
    ):
        modules.append((name, graph))
    return modules, make_decoder_bindings(inventory, families), vision


def compile_model(modules, host):
    target = tvm.target.Target("webgpu", host=host)
    pipeline = tvm.transform.Sequential(
        [relax.get_default_pipeline(target), guard_model_grids]
    )
    linked = link_modules(modules)
    with tvm.transform.PassContext(disabled_pass=["StaticPlanBlockMemory", "FuseOps"]):
        return relax.build(linked, target=target, relax_pipeline=pipeline)


def stage_assets(staging, inventory, decoder, vision, checkpoint, scoring, subset=None):
    checkpoint_bytes, checkpoint_digest = FILE_PINS["model.safetensors"]
    if (inventory["bytes"], inventory["sha256"]) != (
        checkpoint_bytes,
        checkpoint_digest,
    ):
        raise ValueError(
            "Cannot stage E4B artifacts without the complete pinned checkpoint"
        )
    binary = metadata(staging / "graph.wasm")
    put_json(staging / "source-inventory.json", inventory)
    lineage = dict(repository=REPOSITORY, revision=REVISION)
    bindings = dict(
        **lineage,
        sourceInventorySha256=metadata(staging / "source-inventory.json")["sha256"],
    )
    put_json(
        staging / "decoder-bindings.json",
        dict(
            format="web-decision-gemma4-v2-decoder-bindings-v1",
            **bindings,
            sourceGraphArtifacts={str(i): binary for i in FAMILIES},
            layers=decoder,
        ),
    )
    put_json(
        staging / "vision-bindings.json",
        dict(
            format="web-decision-gemma4-v2-vision-bindings-v1",
            **bindings,
            sourceGraphs={role: binary for role in ("patch", "layer", "projection")},
            **vision,
        ),
    )
    config = transformers.AutoConfig.from_pretrained(
        str(checkpoint), local_files_only=True
    ).text_config
    rotary = Gemma4TextRotaryEmbedding(config, device="cpu")
    for kind, layer, length in (
        ("local", "sliding_attention", 128),
        ("global", "full_attention", 256),
    ):
        values = getattr(rotary, f"{layer}_inv_freq").numpy().astype("<f4")
        if values.shape != (length,):
            raise ValueError("Unexpected E4B rotary table")
        values.tofile(staging / f"rope-{kind}.f32")
    shutil.copyfile(scoring, staging / "scoring-e4b.bin")
    for notice in ("LICENSE", "NOTICE"):
        shutil.copyfile(checkpoint / notice, staging / notice)
    files = {path.name: metadata(path) for path in sorted(staging.iterdir())}
    manifest = staging / "gemma4-v2-e4b.json"
    put_json(
        manifest,
        dict(
            format="web-decision-gemma4-e4b-v2-development-v1",
            **lineage,
            checkpointSha256=checkpoint_digest,
            checkpointVerification={
                "method": "complete-sha256",
                "bytes": checkpoint_bytes,
            },
            **({"conversionSubset": subset} if subset is not None else {}),
            files=files,
        ),
    )
    return metadata(manifest)


def build(args):
    verify_build_environment()
    if metadata(args.scoring) != {"bytes": SCORING_BYTES, "sha256": SCORING_SHA256}:
        raise ValueError("Unexpected E4B scoring asset pin")
    sys.path.insert(0, str(ROOT / "scripts/kanana"))
    sys.path.insert(0, str(ROOT / "scripts/strands/qwen35"))
    from qwen35_tvm_build import (
        export_tvmjs,
        verify_emsdk_checkout,
        verify_tvm_checkout,
    )

    verify_tvm_checkout(args.tvm_source)
    verify_emsdk_checkout(args.emsdk)
    inventory, subset = (
        open_verified_subset(
            args.checkpoint,
            args.source_inventory,
            args.inventory_sha256,
            args.subset_receipt_sha256,
        )
        if args.source_inventory is not None
        else (prepare(args.checkpoint), None)
    )
    modules, decoder, vision = make_modules(args.checkpoint, inventory)
    executable = compile_model(
        modules, {"kind": "llvm", "mtriple": "wasm32-unknown-unknown-wasm"}
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "model"
        staging.mkdir()
        export_tvmjs(executable, staging / "graph.wasm", args.emsdk, args.tvm_source)
        identity = stage_assets(
            staging, inventory, decoder, vision, args.checkpoint, args.scoring, subset
        )
        verify_tvm_checkout(args.tvm_source)
        staging.rename(args.output)
    print(json.dumps(identity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "scoring", "tvm-source", "emsdk", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--inventory-sha256")
    parser.add_argument("--subset-receipt-sha256")
    args = parser.parse_args()
    supplied = (
        args.source_inventory,
        args.inventory_sha256,
        args.subset_receipt_sha256,
    )
    if any(supplied) and not all(supplied):
        parser.error("Provide all three verified subset provenance arguments together")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    if not (args.checkpoint / "model.safetensors").is_file():
        parser.error("The complete pinned Strands E4B v2 model.safetensors is required")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("output must be a new directory in an existing parent")
    build(args)


if __name__ == "__main__":
    main()

"""Verify offline Strands E4B v2 input pins and prepare range metadata."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

from build_source_inventory import (
    hash_stream_segments,
    make_segments,
    read_header,
    read_header_bytes,
)

REPOSITORY = "StrandsAgents/strands-decider-E4B-gemma4-v2-2611"
REVISION = "1717bca732ba4ef8c8c531fbc9875fafaf858811"
BASE = "google/gemma-4-E4B-it"
BASE_REVISION = "ee0ef6023621cff504d758262d4e04895a5af4a2"
# Hugging Face tree object IDs at REVISION. LFS entries pin the payload SHA-256.
FILE_PINS = {
    "model.safetensors": (
        15992595884,
        "125f1bb17ddcc6806b706675840d706b1fbdef9f75a001ee536ab1657e9d5cfd",
    ),
    "config.json": (5145, "d68960fdcce766f2bfe41436325a8a483a74d125"),
    "decision_config.json": (5746, "2904bfd4cb687a530e4072c4fccf5e5a36dfb524"),
    "processor_config.json": (1689, "5465974d23e1eca2c46c2809b26c997946ce0d90"),
    "tokenizer.json": (
        32169626,
        "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    ),
    "tokenizer_config.json": (3082, "6068e357379d36f823c377e30efb101fa2c67fe4"),
    "readout.safetensors": (
        1305712,
        "9e811750f3561cd607ba1fad78ab2ad2f29f8b43a527f07f4e8554f367af6e5c",
    ),
    "golden_vectors.jsonl": (
        15462953,
        "b12c105e1b917fa7d44f370d4fa55f20516b05bef938bea38445637fc8f2d44a",
    ),
    "LICENSE": (11358, "d645695673349e3947e8e5ae42332d0ac3164cd7"),
    "NOTICE": (714, "00307d3af9c481f29589c017498d992c8f9d6005"),
}


def verified_asset(path, size, object_id):
    if path.stat().st_size != size:
        raise ValueError(f"E4B v2 input size differs from its pin: {path.name}")
    if len(object_id) == 40:
        payload = path.read_bytes()
        git_blob = hashlib.sha1(
            f"blob {size}\0".encode() + payload, usedforsecurity=False
        )
        digest = hashlib.sha256(payload).hexdigest()
        actual = git_blob.hexdigest()
    else:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        actual = digest
    if actual != object_id:
        raise ValueError(f"E4B v2 input differs from its pin: {path.name}")
    return {"bytes": size, "sha256": digest}


def verify_small_inputs(root):
    assets = {
        name: verified_asset(root / name, size, oid)
        for name, (size, oid) in FILE_PINS.items()
        if name != "model.safetensors"
    }
    check_small_input_shapes(root)
    return assets


def check_small_input_shapes(root):
    text = json.loads((root / "config.json").read_bytes())["text_config"]
    expected = {
        "hidden_size": 2560,
        "num_hidden_layers": 42,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_kv_shared_layers": 18,
        "head_dim": 256,
        "global_head_dim": 512,
        "hidden_size_per_layer_input": 256,
        "intermediate_size": 10240,
        "vocab_size": 262144,
    }
    if any(text.get(key) != value for key, value in expected.items()):
        raise ValueError("Unexpected E4B v2 text dimensions")
    layer_types = [
        "full_attention" if i % 6 == 5 else "sliding_attention" for i in range(42)
    ]
    if (
        text.get("layer_types") != layer_types
        or text.get("use_double_wide_mlp") is not False
    ):
        raise ValueError("Unexpected E4B v2 decoder schedule")
    check_decision_config(json.loads((root / "decision_config.json").read_bytes()))
    processor = json.loads((root / "processor_config.json").read_bytes())[
        "image_processor"
    ]
    if [
        processor.get(key)
        for key in ("patch_size", "pooling_kernel_size", "max_soft_tokens")
    ] != [16, 3, 280]:
        raise ValueError("Unexpected E4B v2 image processor dimensions")
    with (root / "readout.safetensors").open("rb") as source:
        _, readout = read_header(source)
    if (
        set(readout) != {"weight"}
        or readout["weight"]["shape"] != [255, 2560]
        or readout["weight"]["length"] != 255 * 2560 * 2
    ):
        raise ValueError("Unexpected E4B v2 readout shape")


def check_decision_config(decision):
    provenance = decision.get("provenance", {})
    codes, tokens = decision.get("codes", []), decision.get("token_ids", [])
    if (
        provenance.get("base_model") != BASE
        or provenance.get("base_revision") != BASE_REVISION
        or (
            decision.get("attention_mode"),
            decision.get("prompt"),
            decision.get("pooling"),
        )
        != ("prefix_bidir", "strands-chat", "last")
        or decision.get("max_length_validated") != 32768
        or len(codes) != 255
        or len(set(codes)) != 255
        or len(tokens) != 255
        or len(set(tokens)) != 255
        or any(type(token) is not int or not 0 <= token < 262144 for token in tokens)
    ):
        raise ValueError("Unexpected E4B v2 decision config")
    for key in ("temperature", "final_logit_softcapping"):
        value = decision.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Unexpected E4B v2 {key}")


def check_model_tensors(tensors):
    sizes = {
        "model.language_model.embed_tokens.weight": [262144, 2560],
        "model.language_model.embed_tokens_per_layer.weight": [262144, 42 * 256],
        "model.language_model.per_layer_model_projection.weight": [42 * 256, 2560],
        "model.language_model.norm.weight": [2560],
        "model.embed_vision.embedding_projection.weight": [2560, 768],
    }
    for name, shape in sizes.items():
        if tensors.get(name, {}).get("shape") != shape:
            raise ValueError(f"Unexpected E4B v2 model tensor: {name}")


def prepare(root, stream=None):
    assets = verify_small_inputs(root)
    model = root / "model.safetensors"
    if stream is not None:
        return stream_inventory(stream, assets)
    size, _ = FILE_PINS[model.name]
    with model.open("rb") as source:
        if model.stat().st_size != size:
            raise ValueError("E4B v2 checkpoint size differs from its pin")
        return stream_inventory(source, assets)


def stream_inventory(stream, assets):
    filename = "model.safetensors"
    size, expected = FILE_PINS[filename]
    header, tensors = read_header_bytes(stream)
    check_model_tensors(tensors)
    digest, chunks = hash_stream_segments(stream, make_segments(tensors, size), header)
    if digest != expected:
        raise ValueError("E4B v2 checkpoint SHA-256 differs from its pin")
    return {
        "format": "web-decision-strands-gemma4-v2-source-v1",
        "repository": REPOSITORY,
        "revision": REVISION,
        "file": filename,
        "bytes": size,
        "sha256": digest,
        "headerBytes": len(header),
        "chunks": chunks,
        "tensors": tensors,
        "smallAssets": assets,
    }


def write_inventory(path, inventory):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".e4b-inventory-", mode="w", delete=False
    ) as output:
        staged = Path(output.name)
        try:
            json.dump(inventory, output, separators=(",", ":"))
            output.write("\n")
            output.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument(
        "--stdin", action="store_true", help="Read the complete checkpoint from stdin."
    )
    args = parser.parse_args()
    if args.inventory.resolve() == (args.checkpoint / "model.safetensors").resolve():
        parser.error("inventory output must differ from the model checkpoint")
    try:
        inventory = prepare(args.checkpoint, sys.stdin.buffer if args.stdin else None)
        write_inventory(args.inventory, inventory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"E4B input verification failed: {error}\n")


if __name__ == "__main__":
    main()

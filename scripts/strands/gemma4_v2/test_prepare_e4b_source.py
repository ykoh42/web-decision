import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_source_inventory import EMBEDDINGS
from prepare_e4b_source import (
    FILE_PINS,
    REVISION,
    check_model_tensors,
    check_small_input_shapes,
    prepare,
    verified_asset,
)


def write_bf16(path, shapes):
    offset = 0
    header = {}
    for name, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(offset))


class TestPrepareE4BSource(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write_small_inputs(self):
        write_bf16(self.root / "readout.safetensors", {"weight": [255, 2560]})
        text = {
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
            "use_double_wide_mlp": False,
            "layer_types": [
                "full_attention" if i % 6 == 5 else "sliding_attention"
                for i in range(42)
            ],
        }
        decision = {
            "codes": [f"decision_{i}" for i in range(255)],
            "token_ids": list(range(255)),
            "attention_mode": "prefix_bidir",
            "prompt": "strands-chat",
            "pooling": "last",
            "max_length_validated": 32768,
            "temperature": 1.0,
            "final_logit_softcapping": 30.0,
            "provenance": {
                "base_model": "google/gemma-4-E4B-it",
                "base_revision": "ee0ef6023621cff504d758262d4e04895a5af4a2",
            },
        }
        processor = {"patch_size": 16, "pooling_kernel_size": 3, "max_soft_tokens": 280}
        for name, value in (
            ("config.json", {"text_config": text}),
            ("decision_config.json", decision),
            ("processor_config.json", {"image_processor": processor}),
        ):
            (self.root / name).write_text(json.dumps(value))
        for name in FILE_PINS.keys() - {
            "model.safetensors",
            "readout.safetensors",
            "config.json",
            "decision_config.json",
            "processor_config.json",
        }:
            (self.root / name).write_text(f"fixture {name}")
        return decision

    def test_verify_inline_git_blob_and_lfs_payload(self):
        p = self.root / "tokenizer_config.json"
        payload = b'{"tokenizer":"fixture"}'
        p.write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        oid = hashlib.sha1(
            f"blob {len(payload)}\0".encode() + payload, usedforsecurity=False
        ).hexdigest()
        for pin in (sha, oid):
            self.assertEqual(
                verified_asset(p, len(payload), pin),
                {"bytes": len(payload), "sha256": sha},
            )
        p.write_bytes(payload.upper())
        for pin in (sha, oid):
            with self.assertRaisesRegex(ValueError, "input differs"):
                verified_asset(p, len(payload), pin)
        with self.assertRaisesRegex(ValueError, "size differs"):
            verified_asset(p, len(payload) - 1, sha)

    def test_rejects_changed_model_decision_and_readout_layout(self):
        decision = self.write_small_inputs()
        check_small_input_shapes(self.root)
        wrong_codes = [decision["codes"][0]] * 255
        (self.root / "decision_config.json").write_text(
            json.dumps({**decision, "codes": wrong_codes})
        )
        with self.assertRaisesRegex(ValueError, "decision config"):
            check_small_input_shapes(self.root)
        (self.root / "decision_config.json").write_text(json.dumps(decision))
        write_bf16(self.root / "readout.safetensors", {"weight": [255, 1536]})
        with self.assertRaisesRegex(ValueError, "readout shape"):
            check_small_input_shapes(self.root)
        with self.assertRaisesRegex(ValueError, "embed_tokens.weight"):
            check_model_tensors({EMBEDDINGS[0]: {"shape": [262144, 1536]}})

    def test_inventory_requires_full_checkpoint_and_all_assets(self):
        self.write_small_inputs()
        model = self.root / "model.safetensors"
        write_bf16(model, {name: [2, 4] for name in EMBEDDINGS})
        pins = {}
        for p in self.root.iterdir():
            payload = p.read_bytes()
            pins[p.name] = (len(payload), hashlib.sha256(payload).hexdigest())
        with (
            patch.dict(FILE_PINS, pins, clear=True),
            patch("prepare_e4b_source.check_model_tensors"),
        ):
            inventory = prepare(self.root)
            self.assertEqual(inventory["revision"], REVISION)
            self.assertEqual(inventory["sha256"], pins[model.name][1])
            self.assertEqual(
                sum(chunk[1] for chunk in inventory["chunks"]), model.stat().st_size
            )
            self.assertEqual(
                inventory["smallAssets"]["golden_vectors.jsonl"]["sha256"],
                pins["golden_vectors.jsonl"][1],
            )
            payload = model.read_bytes()
            model.write_bytes(payload[:-1] + b"\x01")
            with self.assertRaisesRegex(ValueError, "checkpoint SHA-256"):
                prepare(self.root)
            (self.root / "tokenizer.json").unlink()
            with self.assertRaises(FileNotFoundError):
                prepare(self.root)


if __name__ == "__main__":
    unittest.main()

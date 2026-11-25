import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_source_inventory import CHUNK, EMBEDDINGS
from prepare_e4b_source import (
    FILE_PINS,
    REVISION,
    check_model_tensors,
    check_small_input_shapes,
    prepare,
    verified_asset,
    write_inventory,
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


class ForwardOnly:
    def __init__(self, payload, fragment=19):
        self._raw = io.BytesIO(payload)
        self.fragment = fragment
        self.largest_request = 0

    def read(self, count):
        if not 0 < count <= CHUNK:
            raise AssertionError(f"Unexpected unbounded or oversized read: {count}")
        self.largest_request = max(count, self.largest_request)
        return self._raw.read(min(count, self.fragment))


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

    def test_stream_matches_file_inventory_without_seeking(self):
        self.write_small_inputs()
        model = self.root / "model.safetensors"
        write_bf16(model, {**dict.fromkeys(EMBEDDINGS, [130, 8]), "tail": [CHUNK]})
        pins = {}
        for p in self.root.iterdir():
            pins[p.name] = (
                p.stat().st_size,
                hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        payload = model.read_bytes()
        with (
            patch.dict(FILE_PINS, pins, clear=True),
            patch("prepare_e4b_source.check_model_tensors"),
        ):
            local = prepare(self.root)
            model.unlink()
            streamed = ForwardOnly(payload, fragment=317)
            actual = prepare(self.root, streamed)
        self.assertEqual(actual, local)
        self.assertEqual(streamed.largest_request, CHUNK)
        self.assertFalse(model.exists())
        for offset, length, digest in actual["chunks"]:
            self.assertEqual(
                digest, hashlib.sha256(payload[offset : offset + length]).hexdigest()
            )

    def test_stream_rejects_truncation_extra_bytes_and_full_hash_mismatch(self):
        model = self.root / "model.safetensors"
        write_bf16(model, dict.fromkeys(EMBEDDINGS, [2, 4]))
        payload = model.read_bytes()
        output = self.root / "inventory.json"
        output.write_text("previous inventory")
        invalid = (
            (b"", "Truncated"),
            (payload[:4], "Truncated"),
            (payload[:23], "Truncated"),
            (payload[:-1], "Truncated"),
            (payload + b"extra", "expected end"),
            (payload[:-1] + b"\x01", "checkpoint SHA-256"),
        )
        with (
            patch.dict(
                FILE_PINS,
                {model.name: (len(payload), hashlib.sha256(payload).hexdigest())},
            ),
            patch("prepare_e4b_source.verify_small_inputs", return_value={}),
            patch("prepare_e4b_source.check_model_tensors"),
        ):
            for data, error in invalid:
                with self.subTest(length=len(data), error=error):
                    with self.assertRaisesRegex(ValueError, error):
                        write_inventory(output, prepare(self.root, ForwardOnly(data)))
                    self.assertEqual(output.read_text(), "previous inventory")
            write_inventory(output, prepare(self.root, ForwardOnly(payload)))
            self.assertEqual(json.loads(output.read_text())["bytes"], len(payload))

    def test_atomic_output_preserves_existing_bytes_on_serialization_failure(self):
        output = self.root / "inventory.json"
        output.write_text("original")
        with self.assertRaises(TypeError):
            write_inventory(output, {"unexpected": object()})
        self.assertEqual(output.read_text(), "original")
        self.assertEqual(list(self.root.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()

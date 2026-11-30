"""Regression tests for E4B v1 reference inputs and source verification."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import e4b_full_reference as reference

ROOT = Path(__file__).parent


class ReferenceInputs(unittest.TestCase):
    def test_original_reference_rejects_unpinned_engine_versions(self):
        reference.verify_versions(reference.EXPECTED_VERSIONS)
        with self.assertRaisesRegex(ValueError, "Unexpected torch version"):
            reference.verify_versions({**reference.EXPECTED_VERSIONS, "torch": "0.0.0"})

    def test_real_fixture_covers_contract_edges_and_batching(self):
        raw = (ROOT / "e4b_reference_requests.json").read_bytes()
        cases = {
            case["name"]: case["request"] for case in reference.select_cases(raw, [])
        }
        self.assertEqual(
            len(cases["choice-min"]["questions"]["selection"]["criteria"]), 2
        )
        self.assertEqual(
            len(cases["choice-max"]["questions"]["selection"]["criteria"]), 255
        )
        self.assertEqual(len(cases["score-min"]["questions"]["rating"]["criteria"]), 2)
        self.assertEqual(len(cases["score-max"]["questions"]["rating"]["criteria"]), 10)
        self.assertEqual(len(cases["batch-33"]["questions"]), 33)
        self.assertEqual(
            {item["type"] for item in cases["mixed"]["questions"].values()},
            {"choice", "noul", "score"},
        )
        self.assertEqual(
            reference.select_cases(raw, ["choice-min"])[0]["name"], "choice-min"
        )
        with self.assertRaises(ValueError):
            reference.select_cases(raw, ["missing"])
        with self.assertRaises(ValueError):
            reference.select_cases(b'[{"name":"x"},{"name":"x"}]', [])

    def test_original_asset_corruption_fails_before_model_load(self):
        def digest(value):
            return hashlib.sha256(value).hexdigest()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint, base = root / "checkpoint", root / "base"
            checkpoint.mkdir()
            base.mkdir()
            (checkpoint / "head.safetensors").write_bytes(b"head")
            (base / "model.safetensors").write_bytes(b"base")
            (base / "config.json").write_bytes(b"config")
            with (
                patch.object(reference, "PINS", {"head.safetensors": digest(b"head")}),
                patch.object(reference, "BASE_SHA256", digest(b"base")),
                patch.object(reference, "BASE_CONFIG_SHA256", digest(b"config")),
            ):
                self.assertEqual(
                    reference.verify_assets(checkpoint, base)["base/config.json"],
                    digest(b"config"),
                )
                (checkpoint / "head.safetensors").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "checkpoint file"):
                    reference.verify_assets(checkpoint, base)
                (checkpoint / "head.safetensors").write_bytes(b"head")
                (base / "config.json").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "base file"):
                    reference.verify_assets(checkpoint, base)

    def test_official_tag_and_main_have_identical_model_files(self):
        evidence = json.loads((ROOT / "e4b_source_revision_evidence.json").read_bytes())
        self.assertEqual(evidence["tagRevision"], reference.MODEL_REVISION)
        self.assertEqual(evidence["tag"], "261009")
        tag = {item["path"]: item for item in evidence["tagFiles"]}
        main = {item["path"]: item for item in evidence["mainFiles"]}
        self.assertEqual(set(tag), set(main))
        self.assertEqual(
            [path for path in tag if tag[path] != main[path]], ["README.md"]
        )
        self.assertEqual(
            tag["head.safetensors"]["lfsSha256"], reference.PINS["head.safetensors"]
        )
        self.assertEqual(
            tag["lora/adapter_model.safetensors"]["lfsSha256"],
            reference.PINS["lora/adapter_model.safetensors"],
        )
        self.assertEqual(
            tag["tokenizer.json"]["lfsSha256"], reference.PINS["tokenizer.json"]
        )


if __name__ == "__main__":
    unittest.main()

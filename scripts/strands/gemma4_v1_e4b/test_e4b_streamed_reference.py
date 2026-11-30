"""Check original-rendering preparation without loading model weights or a GPU."""

import json
import os
import unittest
from pathlib import Path

import e4b_full_reference as pins
import e4b_streamed_reference as reference

ROOT = Path(__file__).parent
CHECKPOINT = os.environ.get("E4B_CHECKPOINT_DIR")


class ReferencePreparation(unittest.TestCase):
    def test_request_hash_is_stable_across_javascript_and_python(self):
        cases = json.loads((ROOT / "e4b_reference_requests.json").read_text())
        hashes = {
            case["name"]: reference.request_digest(case["request"]) for case in cases
        }
        self.assertEqual(
            hashes["mixed"],
            "a5c28b33d0c2cb27e5b68d3fc52b238a672c64f6eacd766391928fec65af6c34",
        )
        self.assertEqual(
            hashes["structured-unicode"],
            "3d48e49253eb8adfc2f7eedfc7985706af4f3aec6563ebd8c9ed34fb51c1ff7e",
        )

    @unittest.skipUnless(
        CHECKPOINT, "Pinned original tokenizer and upstream Python source required"
    )
    def test_original_tokenizer_keeps_255_choice_slots_and_all_33_batch_questions(self):
        from tokenizers import Tokenizer

        tokenizer_path = Path(CHECKPOINT) / "tokenizer.json"
        self.assertEqual(pins.sha256(tokenizer_path), pins.PINS["tokenizer.json"])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        cases = json.loads((ROOT / "e4b_reference_requests.json").read_text())
        rows = reference.prepare_rows(
            cases, tokenizer, None, 4096, None, lambda *_: (None, None)
        )
        self.assertEqual(len(rows), 42)
        for row in rows:
            self.assertEqual(len(row["positions"]), row["question"].n_slots)
            self.assertEqual(row["positions"], sorted(set(row["positions"])))
            self.assertTrue(
                all(0 <= position < len(row["tokens"]) for position in row["positions"])
            )
        maximum = next(row for row in rows if row["case"] == "choice-max")
        self.assertEqual(len(maximum["positions"]), 255)
        self.assertEqual(len(maximum["tokens"]), 2482)
        self.assertEqual(sum(row["case"] == "batch-33" for row in rows), 33)


if __name__ == "__main__":
    unittest.main()

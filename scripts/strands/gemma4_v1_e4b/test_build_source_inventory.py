"""Exercise source range integrity with small, independently constructed files."""

import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_source_inventory import build, read_tensors


def source(header, data):
    encoded = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(encoded)) + encoded + data


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.descriptors = {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
        }
        self.content = source(self.descriptors, bytes(range(12)))

    def test_hashes_entire_file_and_keeps_exact_tensor_ranges(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input"
            path.write_bytes(self.content)
            info = {
                "bytes": len(self.content),
                "sha256": hashlib.sha256(self.content).hexdigest(),
                "dtype": "F32",
            }
            with patch.dict("build_source_inventory.SOURCES", {"head": info}):
                result = build(path, "head")
            self.assertEqual(result["chunks"], [[0, len(self.content), info["sha256"]]])
            self.assertEqual(result["tensors"]["a"]["offset"], result["headerBytes"])
            self.assertEqual(
                result["tensors"]["b"]["offset"], result["headerBytes"] + 8
            )

    def test_rejects_corruption_even_when_header_is_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input"
            path.write_bytes(self.content[:-1] + b"x")
            info = {
                "bytes": len(self.content),
                "sha256": hashlib.sha256(self.content).hexdigest(),
                "dtype": "F32",
            }
            with (
                patch.dict("build_source_inventory.SOURCES", {"head": info}),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                build(path, "head")

    def test_rejects_overlap_gap_wrong_dtype_and_bad_shape(self):
        for descriptor in (
            {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
            {"dtype": "F32", "shape": [1], "data_offsets": [12, 16]},
            {"dtype": "BF16", "shape": [1], "data_offsets": [8, 12]},
            {"dtype": "F32", "shape": [2], "data_offsets": [8, 12]},
        ):
            header = dict(self.descriptors, b=descriptor)
            data = source(header, bytes(range(12)))
            with self.subTest(descriptor=descriptor), self.assertRaises(ValueError):
                read_tensors(io.BytesIO(data), len(data), "F32")

    def test_rejects_truncated_and_duplicate_header(self):
        with self.assertRaises(ValueError):
            read_tensors(io.BytesIO(self.content[:4]), 4, "F32")
        header = b'{"a":{},"a":{}}'
        payload = struct.pack("<Q", len(header)) + header
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_tensors(io.BytesIO(payload), len(payload), "F32")


if __name__ == "__main__":
    unittest.main()

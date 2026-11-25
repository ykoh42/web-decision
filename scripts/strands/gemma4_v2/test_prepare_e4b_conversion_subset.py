import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_source_inventory import read_header
from prepare_e4b_conversion_subset import (
    CHECKPOINT,
    CONVERSION_TENSORS,
    FAMILIES,
    MANIFEST,
    SOURCE_FORMAT,
    digest,
    fetch_range,
    open_verified_subset,
    plan,
    stage_subset,
)
from prepare_e4b_source import FILE_PINS, REPOSITORY, REVISION


def fixture():
    names = [
        CONVERSION_TENSORS[0],
        "model.audio_tower.skip",
        *CONVERSION_TENSORS[1:],
        *(f"model.language_model.layers.{i}.selected" for i in FAMILIES),
        "model.language_model.layers.1.unselected",
        "model.vision_tower.selected",
        "model.embed_vision.selected",
    ]
    payload = bytes(range(12 * len(names)))
    tensors = {
        name: dict(shape=[6], offset=i * 12, length=12, dtype="BF16")
        for i, name in enumerate(names)
    }
    chunks = [
        [i, len(payload[i : i + 7]), hashlib.sha256(payload[i : i + 7]).hexdigest()]
        for i in range(0, len(payload), 7)
    ]
    return payload, {
        "format": SOURCE_FORMAT,
        "repository": REPOSITORY,
        "revision": REVISION,
        "file": CHECKPOINT,
        "bytes": len(payload),
        "sha256": digest(payload),
        "headerBytes": 0,
        "chunks": chunks,
        "tensors": tensors,
        "smallAssets": {},
    }


class TestConversionSubset(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.body, self.inventory = fixture()

    def test_projects_only_listed_tensors_and_rechecks_receipt(self):
        source = self.root / "source-inventory.json"
        raw = json.dumps(self.inventory).encode()
        source.write_bytes(raw)
        output = self.root / "conversion"
        calls = []

        def fetch(start, size, total):
            calls.append((start, size))
            self.assertEqual(total, len(self.body))
            return self.body[start : start + size]

        with (
            patch.dict(FILE_PINS, {CHECKPOINT: (len(self.body), digest(self.body))}),
            patch("prepare_e4b_conversion_subset.verify_small_inputs", return_value={}),
            patch("prepare_e4b_conversion_subset.require_free"),
        ):
            result = stage_subset(self.inventory, digest(raw), self.root, output, fetch)
            receipt = digest((output / MANIFEST).read_bytes())
            actual, report = open_verified_subset(output, source, digest(raw), receipt)
            self.assertEqual(actual, self.inventory)
            self.assertEqual(report, result)
            self.assertEqual(result["tensorCount"], 9)
            self.assertEqual(result["transferBytes"], sum(size for _, size in calls))
            projected = (output / CHECKPOINT).read_bytes()
            with (output / CHECKPOINT).open("rb") as f:
                _, tensors = read_header(f)
            self.assertEqual(
                set(tensors),
                set(actual["tensors"])
                - {
                    "model.audio_tower.skip",
                    "model.language_model.layers.1.unselected",
                },
            )
            for name, current in tensors.items():
                old = actual["tensors"][name]
                self.assertEqual(
                    projected[
                        current["offset"] : current["offset"] + current["length"]
                    ],
                    self.body[old["offset"] : old["offset"] + old["length"]],
                )
            (output / CHECKPOINT).write_bytes(
                projected[:-1] + bytes([projected[-1] ^ 1])
            )
            with self.assertRaisesRegex(ValueError, "subset bytes"):
                open_verified_subset(output, source, digest(raw), receipt)

    def test_discards_partial_subset_on_corruption_and_applies_disk_guard(self):
        output = self.root / "conversion"

        def corrupt(start, size, _total):
            return self.body[start : start + size - 1] + b"\xff"

        with (
            patch("prepare_e4b_conversion_subset.verify_small_inputs", return_value={}),
            patch("prepare_e4b_conversion_subset.require_free"),
        ):
            with self.assertRaisesRegex(ValueError, "range size or SHA-256"):
                stage_subset(self.inventory, "unused", self.root, output, corrupt)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.iterdir()), [])
        with patch("prepare_e4b_conversion_subset.MIN_FREE", 10**30):
            with self.assertRaisesRegex(ValueError, "14 GiB"):
                stage_subset(self.inventory, "unused", self.root, output, corrupt)
        self.assertFalse(output.exists())

    def test_reads_only_bounded_identity_206_and_rejects_other_origins(self):
        class Response(io.BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 4-6/100"}

            def geturl(self):
                return self.url

            def read(self, size):
                if size != 4:
                    raise AssertionError(
                        "Requested anything other than range length plus EOF"
                    )
                return super().read(size)

        response = Response(b"abc")
        response.url = "https://cdn.example.test/file"
        with patch("urllib.request.urlopen", return_value=response) as open_url:
            self.assertEqual(fetch_range(4, 3, 100), b"abc")
        request = open_url.call_args.args[0]
        self.assertEqual(request.headers["Range"], "bytes=4-6")
        self.assertEqual(request.headers["Accept-encoding"], "identity")
        self.assertIn(f"/resolve/{REVISION}/{CHECKPOINT}", request.full_url)
        for status, url in (
            (200, "https://cdn.example.test/file"),
            (206, "http://cdn.example.test/file"),
        ):
            response = Response(b"abc")
            response.status = status
            response.url = url
            with patch("urllib.request.urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Unexpected E4B HTTP range"):
                    fetch_range(4, 3, 100)

    def test_rejects_inventory_gap(self):
        self.inventory["chunks"][1][0] += 1
        with self.assertRaisesRegex(ValueError, "original checkpoint ranges"):
            plan(self.inventory)


if __name__ == "__main__":
    unittest.main()

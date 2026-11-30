"""Fail-closed checks for graph-specific E4B layer binding generation."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from build_all_layer_bindings import representative


class BatchBindingTest(unittest.TestCase):
    def test_original_layer_families(self):
        self.assertEqual(
            [
                representative(index)
                for index in (0, 5, 6, 11, 22, 23, 24, 29, 30, 35, 41)
            ],
            [0, 5, 0, 5, 0, 5, 24, 29, 24, 29, 29],
        )

    def test_bad_graph_pin_or_duplicate_layers_never_create_output(self):
        builder = Path(__file__).with_name("build_all_layer_bindings.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            graph, report, output = (
                root / "graph.wasm",
                root / "report.json",
                root / "result",
            )
            graph.write_bytes(b"graph")
            graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
            report.write_text(json.dumps({"wasm": {"wasm_sha256": graph_hash}}))
            report_hash = hashlib.sha256(report.read_bytes()).hexdigest()
            for graph_pin, layers in (
                ("0" * 64, [0]),
                (graph_hash, [0, 0]),
                (graph_hash, [42]),
            ):
                command = [
                    sys.executable,
                    str(builder),
                    str(root),
                    str(root),
                    str(graph),
                    graph_pin,
                    str(report),
                    report_hash,
                    str(output),
                    "--layers",
                    *map(str, layers),
                ]
                with self.subTest(graph_pin=graph_pin, layers=layers):
                    self.assertNotEqual(
                        subprocess.run(
                            command, capture_output=True, check=False
                        ).returncode,
                        0,
                    )
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

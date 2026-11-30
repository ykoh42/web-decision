"""CPU-only checks for the release build wrapper; no compiler or GPU is started."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

MODULE_PATH = Path(__file__).with_name("build_release_evidence.py")
SPEC = importlib.util.spec_from_file_location("e4b_release_builder", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TestReleaseEvidenceBuilder(unittest.TestCase):
    def test_build_environment_rejects_mismatched_peft_version(self):
        def version(name):
            return "0.20.0" if name == "peft" else MODULE.PACKAGES[name]

        git_results = ["", MODULE.TVM_REVISION, "", MODULE.EMSDK_REVISION]
        with (
            patch.object(MODULE, "git", side_effect=git_results),
            patch.object(
                MODULE, "sha", side_effect=lambda path: MODULE.RUNTIME_BC[path.name]
            ),
            patch.object(MODULE.importlib.metadata, "version", side_effect=version),
        ):
            with self.assertRaisesRegex(ValueError, "Python build packages differ"):
                MODULE.environment(
                    Path("/a"),
                    Path("/b"),
                    Path("/c"),
                    Path("/d"),
                    Path("/e"),
                    Path("/f"),
                )

    def test_installed_compiler_must_match_pinned_wheel(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tvm").mkdir()
            installed = root / "tvm/__init__.py"
            installed.write_bytes(b"original compiler")
            wheel = root / "compiler.whl"
            with ZipFile(wheel, "w") as archive:
                archive.writestr("tvm/__init__.py", b"original compiler")
            pins = {"apache-tvm": ("tvm", MODULE.sha(wheel))}
            distribution = SimpleNamespace(locate_file=lambda _: root)
            with (
                patch.object(MODULE, "WHEELS", pins),
                patch.object(
                    MODULE.importlib.metadata, "distribution", return_value=distribution
                ),
            ):
                self.assertEqual(
                    MODULE.verify_wheel("apache-tvm", wheel)["verifiedFiles"], 1
                )
                installed.write_bytes(b"modified compiler")
                with self.assertRaisesRegex(ValueError, "differs from its wheel"):
                    MODULE.verify_wheel("apache-tvm", wheel)
                installed.write_bytes(b"original compiler")
                (root / "tvm/extra.py").write_bytes(b"unpinned")
                with self.assertRaisesRegex(ValueError, "Unexpected installed"):
                    MODULE.verify_wheel("apache-tvm", wheel)

    def test_checkpoint_size_and_hash_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "lora").mkdir()
            (root / "model.safetensors").write_bytes(b"base")
            (root / "lora/adapter_model.safetensors").write_bytes(b"adapter")
            (root / "head.safetensors").write_bytes(b"head")
            import hashlib

            def pin(name, data):
                return (name, len(data), hashlib.sha256(data).hexdigest())

            weights = {
                "base": pin("model.safetensors", b"base"),
                "adapter": pin("lora/adapter_model.safetensors", b"adapter"),
                "head": pin("head.safetensors", b"head"),
            }
            with patch.object(MODULE, "WEIGHTS", weights):
                self.assertEqual(
                    set(MODULE.checkpoint_files(root, root, True)), set(weights)
                )
                (root / "head.safetensors").write_bytes(b"xxxx")
                with self.assertRaisesRegex(ValueError, "head"):
                    MODULE.checkpoint_files(root, root, True)

    def test_source_and_tvm_dirty_states_fail_closed(self):
        def versions(name):
            return MODULE.PACKAGES[name]

        with patch.object(MODULE.importlib.metadata, "version", versions):
            with patch.object(MODULE, "git", return_value="dirty"):
                with self.assertRaisesRegex(ValueError, "source checkout"):
                    MODULE.environment(
                        Path("/a"),
                        Path("/b"),
                        Path("/c"),
                        Path("/d"),
                        Path("/e"),
                        Path("/f"),
                    )
            with patch.object(
                MODULE, "git", side_effect=["", MODULE.TVM_REVISION, "dirty"]
            ):
                with self.assertRaisesRegex(ValueError, "TVM source"):
                    MODULE.environment(
                        Path("/a"),
                        Path("/b"),
                        Path("/c"),
                        Path("/d"),
                        Path("/e"),
                        Path("/f"),
                    )


if __name__ == "__main__":
    unittest.main()

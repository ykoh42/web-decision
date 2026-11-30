"""Distinguish the base model's vision weights from v1 serving support."""

import os
import unittest
from pathlib import Path

from safetensors import safe_open
from strands_decider.infer import SystemOneEngine
from strands_decider.modeling import StrandsDeciderConfig
from strands_decider.schema import NoulQuestion, SystemOneRequest
from strands_decider.vision import VisionDeciderModel
from tiled_layer import CONFIG_PINS, verify_file


@unittest.skipUnless(os.getenv("E4B_BASE_DIR"), "Pinned E4B base checkpoint required")
class UpstreamVisionSupportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(os.environ["E4B_BASE_DIR"])
        verify_file(cls.base / "config.json", CONFIG_PINS["config.json"])

    def test_base_has_vision_tower_but_v1_vision_engine_rejects_gemma4(self):
        with safe_open(
            str(self.base / "model.safetensors"), framework="pt", device="cpu"
        ) as source:
            names = source.keys()
            self.assertEqual(
                sum(name.startswith("model.vision_tower.") for name in names), 658
            )
            self.assertEqual(
                sum(name.startswith("model.embed_vision.") for name in names), 1
            )
        config = StrandsDeciderConfig(base_model=str(self.base))
        with self.assertRaisesRegex(
            ValueError,
            "image input needs a multimodal qwen3_5 checkpoint, got 'gemma4'",
        ):
            VisionDeciderModel._load_torso(
                config, device_map=None, attn_implementation=None
            )

    def test_v1_text_engine_refuses_an_image_instead_of_ignoring_it(self):
        engine = object.__new__(SystemOneEngine)
        request = SystemOneRequest(
            state="",
            questions={"question": NoulQuestion(instructions="Check")},
            images=["aW1hZ2U="],
        )
        with self.assertRaisesRegex(ValueError, "this engine has no vision tower"):
            engine.evaluate(request)


if __name__ == "__main__":
    unittest.main()

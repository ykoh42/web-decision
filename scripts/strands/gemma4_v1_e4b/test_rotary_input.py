"""Check E4B rotary positions against the pinned upstream implementation."""

import os
import unittest
from pathlib import Path

import numpy as np
import torch
import tvm
from rotary_input import RotaryInput, lower_rotary
from tiled_layer import CONFIG_PINS, verify_file
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
from tvm import relax


@unittest.skipUnless(os.getenv("E4B_BASE_DIR"), "Pinned E4B checkpoint required")
class RotaryInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(os.environ["E4B_BASE_DIR"])
        verify_file(base / "config.json", CONFIG_PINS["config.json"])
        cls.config = AutoConfig.from_pretrained(base, local_files_only=True).text_config

    def test_positions_across_sliding_and_configured_context_edge(self):
        positions = torch.tensor(
            [[0, 1, 511, 512, 131071, 131072, 131073]], dtype=torch.int32
        )
        original = Gemma4TextRotaryEmbedding(self.config)
        for family in ("sliding_attention", "full_attention"):
            with self.subTest(family=family), torch.no_grad():
                module, weights = lower_rotary(RotaryInput(self.config, family))
                with tvm.transform.PassContext(
                    disabled_pass=["StaticPlanBlockMemory", "FuseOps"]
                ):
                    vm = relax.VirtualMachine(
                        relax.build(module, target="llvm"), tvm.cpu()
                    )
                for length in (1, 3, 7):
                    selected = positions[:, -length:]
                    hidden = torch.zeros((1, length, 2560), dtype=torch.bfloat16)
                    expected = original(hidden, selected, layer_type=family)
                    actual = vm["main"](
                        tvm.runtime.tensor(selected.numpy()),
                        *(tvm.runtime.tensor(weight.numpy()) for weight in weights),
                    )
                    for i, item in enumerate(expected):
                        np.testing.assert_array_equal(
                            actual[i].numpy(), item.float().numpy()
                        )


if __name__ == "__main__":
    unittest.main()

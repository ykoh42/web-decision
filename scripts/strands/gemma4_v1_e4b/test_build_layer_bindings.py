"""Check E4B model-specific tensor names and packed graph parameter bytes."""

import unittest

import torch
from build_layer_bindings import expected_bytes, source_name


class LayerBindingTest(unittest.TestCase):
    def test_base_and_lora_paths_follow_the_original_checkpoint(self):
        self.assertEqual(
            source_name("norm.weight", 0),
            ("base", "model.language_model.layers.0.input_layernorm.weight"),
        )
        self.assertEqual(
            source_name("attention.q_proj.base_layer.weight", 5),
            ("base", "model.language_model.layers.5.self_attn.q_proj.weight"),
        )
        self.assertEqual(
            source_name("block.mlp.up_proj.lora_A.default.weight", 24),
            ("adapter", "base_model.model.layers.24.mlp.up_proj.lora_A.weight"),
        )
        self.assertEqual(
            source_name("block.layer_scalar", 29),
            ("base", "model.language_model.layers.29.layer_scalar"),
        )
        with self.assertRaises(ValueError):
            source_name("unrecognized.weight", 0)

    def test_bf16_padding_matches_tvm_packed_word_format(self):
        value = torch.tensor([1.0, -2.0, 0.5], dtype=torch.bfloat16)
        self.assertEqual(expected_bytes(value), bytes.fromhex("803f00c0003f0000"))
        self.assertEqual(
            expected_bytes(torch.tensor([1.0], dtype=torch.float32)),
            bytes.fromhex("0000803f"),
        )
        with self.assertRaises(ValueError):
            expected_bytes(torch.tensor([1], dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()

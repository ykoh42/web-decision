"""Check streamed E4B embedding inputs against the complete original formula."""

import os
import unittest
from pathlib import Path

import torch
from per_layer_input import HIDDEN, TEXT, WIDTH, WordInput, load_per_layer_stage
from safetensors import safe_open
from streamed_decoder_probe import TOKENS, load_embeddings
from tiled_layer import CONFIG_PINS, CpuStage, import_stage, verify_file
from transformers import AutoConfig


class WordScaleTest(unittest.TestCase):
    def test_scalar_form_matches_upstream_for_every_bf16_pattern(self):
        values = (
            torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        )
        original = values * torch.tensor(HIDDEN**0.5, dtype=torch.bfloat16)
        actual = WordInput()(values)
        self.assertTrue(
            torch.equal(original.view(torch.int16), actual.view(torch.int16))
        )


@unittest.skipUnless(os.getenv("E4B_BASE_DIR"), "Pinned E4B checkpoint required")
class PerLayerInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.base = Path(os.environ["E4B_BASE_DIR"])
        verify_file(cls.base / "config.json", CONFIG_PINS["config.json"])
        cls.config = AutoConfig.from_pretrained(
            cls.base, local_files_only=True
        ).text_config
        cls.hidden, cls.reference = load_embeddings(cls.base, cls.config, TOKENS)
        with safe_open(
            str(cls.base / "model.safetensors"), framework="pt", device="cpu"
        ) as source:
            cls.word_rows = torch.cat(
                [
                    source.get_slice(TEXT + "embed_tokens.weight")[token : token + 1]
                    for token in TOKENS
                ]
            ).unsqueeze(0)
            cls.identity_rows = torch.cat(
                [
                    source.get_slice(TEXT + "embed_tokens_per_layer.weight")[
                        token : token + 1
                    ]
                    for token in TOKENS
                ]
            ).unsqueeze(0)

    def test_word_and_selected_per_layer_original_semantics(self):
        word = WordInput().eval()
        self.assertTrue(torch.equal(word(self.word_rows), self.hidden))
        for layer in (0, 23, 24, 41):
            stage = load_per_layer_stage(
                self.base / "model.safetensors", layer, self.config.rms_norm_eps
            )
            identity = self.identity_rows[:, :, layer * WIDTH : (layer + 1) * WIDTH]
            self.assertTrue(
                torch.equal(stage(self.hidden, identity), self.reference[:, :, layer])
            )

    def test_native_tvm_real_rows_at_shared_boundary(self):
        word_stage = CpuStage(*import_stage(WordInput().eval(), (self.word_rows,)))
        word = torch.from_numpy(word_stage(self.word_rows).numpy()).bfloat16()
        self.assertTrue(torch.equal(word, self.hidden))
        for layer in (0, 24):
            stage = load_per_layer_stage(
                self.base / "model.safetensors", layer, self.config.rms_norm_eps
            )
            identity = self.identity_rows[:, :, layer * WIDTH : (layer + 1) * WIDTH]
            runtime = CpuStage(*import_stage(stage, (self.hidden, identity)))
            actual = torch.from_numpy(runtime(self.hidden, identity).numpy()).bfloat16()
            expected = self.reference[:, :, layer]
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(
                torch.equal(actual, expected),
                f"layer {layer}: max {(actual.float() - expected.float()).abs().max().item()}",
            )


if __name__ == "__main__":
    unittest.main()

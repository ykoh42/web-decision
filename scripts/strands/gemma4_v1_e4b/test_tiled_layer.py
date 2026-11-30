"""Differential checks on actual cached E4B v1 layer and adapter weights."""

import gc
import os
import unittest
from pathlib import Path

import torch
from tiled_layer import BASE_SHA256, ProjectQkv, TiledLayer, load_layer, verify_file
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding


@unittest.skipUnless(
    os.getenv("E4B_BASE_DIR") and os.getenv("E4B_ADAPTER_DIR"),
    "Pinned local checkpoints required",
)
class RealLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_file(Path(os.environ["E4B_BASE_DIR"]) / "model.safetensors", BASE_SHA256)

    def describe_projection_delta(self, original, candidate, hidden, cosine, sine):
        reference = ProjectQkv(original.get_base_model())(hidden, cosine, sine)
        actual = candidate.project(hidden, cosine, sine)
        if not isinstance(reference, tuple):
            reference, actual = (reference,), (actual,)
        for name, expected, value in zip(
            ("query", "key", "value"), reference, actual, strict=False
        ):
            delta = (expected.float() - torch.from_numpy(value.numpy())).abs()
            print(f"{name}: max={delta.max():.8g}, mean={delta.mean():.8g}", flush=True)

    def test_layer_zero_against_original(self):
        torch.set_num_threads(2)
        config, original = load_layer(
            os.environ["E4B_BASE_DIR"], os.environ["E4B_ADAPTER_DIR"], 0
        )
        generator = torch.Generator().manual_seed(59)
        hidden = (
            torch.randn(1, 3, config.hidden_size, generator=generator) / 16
        ).bfloat16()
        per_layer = (
            torch.randn(1, 3, config.hidden_size_per_layer_input, generator=generator)
            / 16
        ).bfloat16()
        positions = torch.arange(3).unsqueeze(0)
        mask = create_sliding_window_causal_mask(
            config=config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
            layer_idx=0,
        )
        rotary = Gemma4TextRotaryEmbedding(config)
        cosine, sine = rotary(hidden, positions, layer_type="sliding_attention")
        with torch.no_grad():
            expected = original(
                hidden,
                per_layer,
                position_embeddings=(cosine, sine),
                attention_mask=mask,
                shared_kv_states={},
                position_ids=positions,
            )
            candidate = TiledLayer(config, original, hidden, per_layer)
            self.describe_projection_delta(original, candidate, hidden, cosine, sine)
            actual, _ = candidate(hidden, per_layer)
        self.assertEqual(expected.shape, actual.shape)
        delta = (expected.float() - actual.float()).abs()
        print(
            f"E4B layer 0: max={delta.max():.8g}, mean={delta.mean():.8g}", flush=True
        )
        # Exploratory regression bounds, not an upstream conformance criterion.
        self.assertLessEqual(delta.max().item(), 0.15)
        self.assertLessEqual(delta.mean().item(), 0.006)
        with torch.no_grad():
            cache = DynamicCache(config=config)
            self.original_chunk(
                original, config, hidden[:, :2], per_layer[:, :2], cache, 0
            )
            expected_suffix = self.original_chunk(
                original, config, hidden[:, 2:], per_layer[:, 2:], cache, 2
            )
            _, prefix = candidate(hidden[:, :2], per_layer[:, :2])
            original_prefix = tuple(value.clone() for value in prefix)
            suffix, appended = candidate(hidden[:, 2:], per_layer[:, 2:], prefix=prefix)
        suffix_delta = (suffix.float() - expected_suffix.float()).abs()
        print(
            f"layer 0 cached suffix: max={suffix_delta.max():.8g}, mean={suffix_delta.mean():.8g}",
            flush=True,
        )
        self.assertLessEqual(suffix_delta.max().item(), 0.15)
        self.assertLessEqual(suffix_delta.mean().item(), 0.006)
        self.assertEqual(appended[0].shape[2], 3)
        self.assertTrue(
            all(
                torch.equal(before, after)
                for before, after in zip(original_prefix, prefix, strict=True)
            )
        )

    def original_chunk(self, model, config, hidden, per_layer, cache, start):
        positions = torch.arange(start, start + hidden.shape[1]).unsqueeze(0)
        mask = create_sliding_window_causal_mask(
            config=config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=cache,
            position_ids=positions,
            layer_idx=0,
        )
        cosine, sine = Gemma4TextRotaryEmbedding(config)(
            hidden, positions, layer_type="sliding_attention"
        )
        return model(
            hidden,
            per_layer,
            position_embeddings=(cosine, sine),
            attention_mask=mask,
            shared_kv_states={},
            past_key_values=cache,
            position_ids=positions,
        )

    def test_shared_kv_producers_and_consumers(self):
        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(61)
        for producer_index, consumer_index, layer_type in (
            (22, 24, "sliding_attention"),
            (23, 29, "full_attention"),
        ):
            with self.subTest(producer=producer_index, consumer=consumer_index):
                shared, reference_shared = None, {}
                for index in (producer_index, consumer_index):
                    config, original = load_layer(
                        os.environ["E4B_BASE_DIR"], os.environ["E4B_ADAPTER_DIR"], index
                    )
                    hidden = (
                        torch.randn(1, 3, config.hidden_size, generator=generator) / 16
                    ).bfloat16()
                    per_layer = (
                        torch.randn(
                            1,
                            3,
                            config.hidden_size_per_layer_input,
                            generator=generator,
                        )
                        / 16
                    ).bfloat16()
                    positions = torch.arange(3).unsqueeze(0)
                    mask_fn = (
                        create_sliding_window_causal_mask
                        if layer_type == "sliding_attention"
                        else create_causal_mask
                    )
                    mask = mask_fn(
                        config=config,
                        inputs_embeds=hidden,
                        attention_mask=None,
                        past_key_values=None,
                        position_ids=positions,
                        layer_idx=index,
                    )
                    rotary = Gemma4TextRotaryEmbedding(config)
                    cosine, sine = rotary(hidden, positions, layer_type=layer_type)
                    with torch.no_grad():
                        expected = original(
                            hidden,
                            per_layer,
                            position_embeddings=(cosine, sine),
                            attention_mask=mask,
                            shared_kv_states=reference_shared,
                            position_ids=positions,
                        )
                        candidate = TiledLayer(config, original, hidden, per_layer)
                        self.describe_projection_delta(
                            original, candidate, hidden, cosine, sine
                        )
                        actual, cache = candidate(hidden, per_layer, shared=shared)
                    delta = (expected.float() - actual.float()).abs()
                    print(
                        f"E4B layer {index}: max={delta.max():.8g}, mean={delta.mean():.8g}",
                        flush=True,
                    )
                    # Exploratory bounds only; full model validation is still required.
                    self.assertLessEqual(delta.max().item(), 0.15)
                    self.assertLessEqual(delta.mean().item(), 0.006)
                    if index == producer_index:
                        self.assertIn(layer_type, reference_shared)
                        shared = cache
                        for actual_kv, expected_kv in zip(
                            cache, reference_shared[layer_type], strict=True
                        ):
                            kv_delta = (actual_kv.float() - expected_kv.float()).abs()
                            print(
                                f"E4B layer {index} KV: max={kv_delta.max():.8g}, mean={kv_delta.mean():.8g}",
                                flush=True,
                            )
                            torch.testing.assert_close(
                                actual_kv.float(),
                                expected_kv.float(),
                                rtol=0.05,
                                atol=0.05,
                            )
                    del candidate, original
                    gc.collect()


if __name__ == "__main__":
    unittest.main()

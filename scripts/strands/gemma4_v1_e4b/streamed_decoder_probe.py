"""Compare all E4B v1 layers sequentially, without loading two 4B models.

Synthetic token IDs and option positions exercise the checkpoint and head but do
not constitute a real decision benchmark or a complete upstream-model run.
"""

import gc
import json
import os
import resource
from pathlib import Path

import torch
import tvm
from pointer_head import load_head, lower_head
from safetensors import safe_open
from safetensors.torch import load_file
from strands_decider.modeling import PointerHead as UpstreamPointerHead
from streamed_mask import streamed_mask
from tiled_layer import (
    BASE_SHA256,
    CpuStage,
    TiledLayer,
    import_stage,
    load_layer,
    verify_file,
)
from transformers.cache_utils import DynamicCache
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4RMSNorm,
    Gemma4TextRotaryEmbedding,
)

TOKENS = (2, 121, 202, 234)
PREFIX = 2
TEXT = "model.language_model."


def load_embeddings(base, config, tokens=TOKENS):
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as weights:

        def rows(name, scale):
            table = weights.get_slice(TEXT + name)
            return torch.cat([table[token : token + 1] for token in tokens]).unsqueeze(
                0
            ) * torch.tensor(scale, dtype=torch.bfloat16)

        hidden = rows("embed_tokens.weight", config.hidden_size**0.5)
        identity = rows(
            "embed_tokens_per_layer.weight", config.hidden_size_per_layer_input**0.5
        )
        projection = weights.get_tensor(TEXT + "per_layer_model_projection.weight")
        norm = (
            Gemma4RMSNorm(config.hidden_size_per_layer_input, eps=config.rms_norm_eps)
            .bfloat16()
            .eval()
        )
        norm.load_state_dict(
            {"weight": weights.get_tensor(TEXT + "per_layer_projection_norm.weight")}
        )
    shape = (
        1,
        len(tokens),
        config.num_hidden_layers,
        config.hidden_size_per_layer_input,
    )
    per_layer = torch.nn.functional.linear(hidden, projection)
    per_layer = (per_layer * config.hidden_size**-0.5).reshape(shape)
    per_layer = (norm(per_layer) + identity.reshape(shape)) * 2.0**-0.5
    return hidden, per_layer


def original_layer(model, config, hidden, per_layer, position, cache, shared):
    attention = model.get_base_model().self_attn
    positions = torch.arange(position, position + hidden.shape[1]).unsqueeze(0)
    mask = streamed_mask(
        position, hidden.shape[1], attention.layer_type == "sliding_attention"
    )
    cosine, sine = Gemma4TextRotaryEmbedding(config)(
        hidden, positions, layer_type=attention.layer_type
    )
    return model(
        hidden,
        per_layer,
        position_embeddings=(cosine, sine),
        attention_mask=mask,
        shared_kv_states=shared,
        position_ids=positions,
        past_key_values=cache,
    )


def score(head_path, hidden, option_positions):
    module, weights = lower_head(load_head(head_path))
    with tvm.transform.PassContext(disabled_pass=["StaticPlanBlockMemory", "FuseOps"]):
        stage = CpuStage(module, weights)
    return torch.from_numpy(
        stage(hidden[:, -1].float(), hidden[:, option_positions].float()).numpy()
    )


def original_score(head_path, hidden, option_positions):
    # load_head verifies the same immutable bytes before the upstream class uses them.
    load_head(head_path)
    head = UpstreamPointerHead(2560, dim=768, dropout=0.05).eval()
    head.load_state_dict(load_file(str(head_path), device="cpu"), strict=True)
    return head(hidden[:, -1].float(), hidden[:, option_positions].float())


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    base = Path(os.environ["E4B_BASE_DIR"])
    adapter = Path(os.environ["E4B_ADAPTER_DIR"])
    head_path = Path(os.environ["E4B_V1_HEAD"])
    verify_file(base / "model.safetensors", BASE_SHA256)
    config, initial = load_layer(base, adapter, 0)
    del initial
    hidden, per_layer = load_embeddings(base, config)
    original_full = hidden.clone()
    original_prefix, original_suffix = (
        hidden[:, :PREFIX].clone(),
        hidden[:, PREFIX:].clone(),
    )
    actual_full = original_full.clone()
    actual_prefix, actual_suffix = original_prefix.clone(), original_suffix.clone()
    original_cache = DynamicCache(config=config)
    original_shared_full, original_shared_prefix, original_shared_split = {}, {}, {}
    actual_shared_full, actual_shared_split = {}, {}
    print(
        json.dumps({"status": "started", "tokens": TOKENS, "base_sha256": BASE_SHA256}),
        flush=True,
    )
    for index in range(config.num_hidden_layers):
        config, original = load_layer(base, adapter, index)
        attention = original.get_base_model().self_attn
        layer_type = attention.layer_type
        inputs = per_layer[:, :, index]
        original_full = original_layer(
            original, config, original_full, inputs, 0, None, original_shared_full
        )
        original_prefix = original_layer(
            original,
            config,
            original_prefix,
            inputs[:, :PREFIX],
            0,
            original_cache,
            original_shared_prefix,
        )
        original_suffix = original_layer(
            original,
            config,
            original_suffix,
            inputs[:, PREFIX:],
            PREFIX,
            original_cache,
            original_shared_split,
        )
        candidate = TiledLayer(config, original, actual_full, inputs)
        if attention.is_kv_shared_layer:
            actual_full, _ = candidate(
                actual_full, inputs, shared=actual_shared_full[layer_type]
            )
            actual_prefix, _ = candidate(
                actual_prefix,
                inputs[:, :PREFIX],
                shared=tuple(
                    value[:, :, :PREFIX] for value in actual_shared_split[layer_type]
                ),
            )
            actual_suffix, _ = candidate(
                actual_suffix,
                inputs[:, PREFIX:],
                shared=actual_shared_split[layer_type],
            )
        else:
            actual_full, full_kv = candidate(actual_full, inputs)
            actual_prefix, prefix_kv = candidate(actual_prefix, inputs[:, :PREFIX])
            actual_suffix, split_kv = candidate(
                actual_suffix, inputs[:, PREFIX:], prefix=prefix_kv
            )
            if attention.store_full_length_kv:
                actual_shared_full[layer_type], actual_shared_split[layer_type] = (
                    full_kv,
                    split_kv,
                )
        delta = (original_full.float() - actual_full.float()).abs()
        print(
            json.dumps(
                {
                    "layer": index,
                    "max": delta.max().item(),
                    "mean": delta.mean().item(),
                    "rss_peak_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                }
            ),
            flush=True,
        )
        del candidate, original
        gc.collect()
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as weights:
        norm = (
            Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).bfloat16().eval()
        )
        norm.load_state_dict({"weight": weights.get_tensor(TEXT + "norm.weight")})
    final = CpuStage(*import_stage(norm, (actual_full,)))
    expected_full, expected_suffix = norm(original_full), norm(original_suffix)
    actual_full = torch.from_numpy(final(actual_full).numpy()).bfloat16()
    actual_suffix = torch.from_numpy(final(actual_suffix).numpy()).bfloat16()
    expected_logits = original_score(head_path, expected_full, [2, 3])
    actual_logits = score(head_path, actual_full, [2, 3])
    expected_split = original_score(head_path, expected_suffix, [0, 1])
    actual_split = score(head_path, actual_suffix, [0, 1])
    print(
        json.dumps(
            {
                "status": "complete",
                "original_logits": expected_logits.tolist(),
                "tvm_logits": actual_logits.tolist(),
                "original_suffix_logits": expected_split.tolist(),
                "tvm_suffix_logits": actual_split.tolist(),
                "max_hidden_delta": (expected_full.float() - actual_full.float())
                .abs()
                .max()
                .item(),
                "max_suffix_hidden_delta": (
                    expected_suffix.float() - actual_suffix.float()
                )
                .abs()
                .max()
                .item(),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()

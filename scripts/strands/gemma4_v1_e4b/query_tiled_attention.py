"""E4B v1 BF16 causal attention for one query tile and its full KV cache."""

import torch
from causal_attention import KV_HEADS, QUERY_HEADS, SLIDING_WINDOW
from tvm import te, tirx
from tvm.relax.frontend.torch import from_exported_program

QUERY_TILE = 64
BF16_MIN = torch.finfo(torch.bfloat16).min


@torch.library.custom_op("e4b_v1::round_bf16", mutates_args=())
def round_bf16(value: torch.Tensor) -> torch.Tensor:
    return value.bfloat16().float()


@round_bf16.register_fake
def round_bf16_fake(value):
    return torch.empty_like(value)


def _round_compute(value):
    def element(*indices):
        bits = tirx.reinterpret("uint32", value[indices])
        rounded = (
            bits + tirx.const(0x7FFF, "uint32") + ((bits >> 16) & 1)
        ) & tirx.const(0xFFFF0000, "uint32")
        is_nan = (
            (bits & tirx.const(0x7F800000, "uint32"))
            == tirx.const(0x7F800000, "uint32")
        ) & ((bits & tirx.const(0x007FFFFF, "uint32")) != 0)
        return tirx.reinterpret("float32", tirx.if_then_else(is_nan, bits, rounded))

    return te.compute(value.shape, element, name="e4b_round_bf16")


def _convert_round(node, importer):
    return importer.block_builder.emit_te(_round_compute, importer.env[node.args[0]])


def _masked_scores(scores, valid, query_start, sliding):
    queries = torch.arange(scores.shape[-2], device=scores.device, dtype=torch.int32)
    keys = torch.arange(scores.shape[-1], device=scores.device, dtype=torch.int32)
    queries = queries + query_start
    allowed = keys[None, :] <= queries[:, None]
    if sliding:
        allowed = allowed & (keys[None, :] > queries[:, None] - SLIDING_WINDOW)
    allowed = allowed & valid[:, None, None, :].bool()
    return scores + torch.where(allowed, 0.0, BF16_MIN)


@torch.library.custom_op("e4b_v1::masked_scores_sliding", mutates_args=())
def masked_scores_sliding(
    scores: torch.Tensor, valid: torch.Tensor, query_start: torch.Tensor
) -> torch.Tensor:
    return _masked_scores(scores, valid, query_start, True)


@masked_scores_sliding.register_fake
def masked_scores_sliding_fake(scores, valid, query_start):
    return torch.empty_like(scores)


@torch.library.custom_op("e4b_v1::masked_scores_full", mutates_args=())
def masked_scores_full(
    scores: torch.Tensor, valid: torch.Tensor, query_start: torch.Tensor
) -> torch.Tensor:
    return _masked_scores(scores, valid, query_start, False)


@masked_scores_full.register_fake
def masked_scores_full_fake(scores, valid, query_start):
    return torch.empty_like(scores)


def _mask_compute(scores, valid, query_start, sliding):
    def element(batch, head, query, key):
        position = tirx.Cast("int32", query) + query_start[()]
        key_position = tirx.Cast("int32", key)
        allowed = (key_position <= position) & (valid[batch, key] != 0)
        if sliding:
            allowed = allowed & (key_position > position - SLIDING_WINDOW)
        bias = tirx.if_then_else(
            allowed, tirx.const(0.0, "float32"), tirx.const(BF16_MIN, "float32")
        )
        return scores[batch, head, query, key] + bias

    return te.compute(scores.shape, element, name="e4b_masked_scores")


def _convert_mask(node, importer, sliding):
    values = [importer.env[arg] for arg in node.args]
    return importer.block_builder.emit_te(_mask_compute, *values, sliding)


class AttentionTile(torch.nn.Module):
    def __init__(self, sliding):
        super().__init__()
        self.sliding = sliding

    def forward(self, query, key, value, valid, query_start):
        key = key.repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
        value = value.repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
        scores = round_bf16(query @ key.transpose(-1, -2))
        mask = masked_scores_sliding if self.sliding else masked_scores_full
        scores = round_bf16(mask(scores, valid, query_start))
        probabilities = round_bf16(torch.softmax(scores, dim=-1))
        return round_bf16(probabilities @ value).transpose(1, 2).contiguous()


def query_tiles(length):
    """Cover every query row without capping or truncating the request."""
    for start in range(0, length, QUERY_TILE):
        yield slice(start, min(start + QUERY_TILE, length))


def lower_attention_tile(sliding, width):
    """Create one dynamic-q/dynamic-k Relax graph with FP32 BF16 transport."""
    if width not in (256, 512):
        raise ValueError("Unexpected E4B attention width")
    queries = torch.export.Dim("queries", min=1)
    keys = torch.export.Dim("keys", min=1)
    inputs = (
        torch.zeros(1, QUERY_HEADS, 3, width),
        torch.zeros(1, KV_HEADS, 7, width),
        torch.zeros(1, KV_HEADS, 7, width),
        torch.ones(1, 7, dtype=torch.int32),
        torch.tensor(4, dtype=torch.int32),
    )
    exported = torch.export.export(
        AttentionTile(sliding).eval(),
        inputs,
        dynamic_shapes=({2: queries}, {2: keys}, {2: keys}, {1: keys}, None),
        strict=False,
    )
    return from_exported_program(
        exported,
        unwrap_unit_return_tuple=True,
        custom_convert_map={
            "round_bf16.default": _convert_round,
            "masked_scores_sliding.default": lambda node, importer: _convert_mask(
                node, importer, True
            ),
            "masked_scores_full.default": lambda node, importer: _convert_mask(
                node, importer, False
            ),
        },
    )

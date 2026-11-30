"""Direct TVM import of Gemma 4 E4B causal grouped-query attention."""

import torch
from tvm.relax.frontend.torch import from_exported_program

QUERY_HEADS = 8
KV_HEADS = 2
SLIDING_WINDOW = 512


class CausalAttention(torch.nn.Module):
    def __init__(self, sliding):
        super().__init__()
        self.sliding = sliding

    def forward(self, query, key, value, valid, query_start):
        keys = key.repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
        values = value.repeat_interleave(QUERY_HEADS // KV_HEADS, dim=1)
        queries = (
            torch.arange(query.shape[2], device=query.device, dtype=torch.int32)
            + query_start
        )
        keys_at = torch.arange(key.shape[2], device=key.device, dtype=torch.int32)
        allowed = keys_at[None, :] <= queries[:, None]
        if self.sliding:
            allowed = allowed & (keys_at[None, :] > queries[:, None] - SLIDING_WINDOW)
        allowed = allowed & valid[:, None, None, :].bool()
        scores = query @ keys.transpose(-1, -2)
        scores = scores.masked_fill(~allowed, torch.finfo(torch.float32).min)
        return (torch.softmax(scores, dim=-1) @ values).transpose(1, 2).contiguous()


def lower_attention(sliding, width):
    """Return dynamic-sequence Relax IR; caller chooses sliding/full family."""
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
        CausalAttention(sliding).eval(),
        inputs,
        dynamic_shapes=({2: queries}, {2: keys}, {2: keys}, {1: keys}, None),
        strict=False,
    )
    return from_exported_program(exported, unwrap_unit_return_tuple=True)

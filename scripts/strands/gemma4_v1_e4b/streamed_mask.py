"""Explicit E4B eager masks for an unpadded prefix or suffix."""

import torch
from transformers.masking_utils import (
    causal_mask_function,
    sliding_window_causal_mask_function,
)


def streamed_mask(position, count, sliding):
    queries = torch.arange(position, position + count)
    keys = torch.arange(position + count)
    function = (
        sliding_window_causal_mask_function(512) if sliding else causal_mask_function
    )
    allowed = function(
        torch.tensor(0), torch.tensor(0), queries[:, None], keys[None, :]
    )
    mask = torch.zeros(allowed.shape, dtype=torch.bfloat16)
    return mask.masked_fill(~allowed, torch.finfo(torch.bfloat16).min).reshape(
        1, 1, count, -1
    )

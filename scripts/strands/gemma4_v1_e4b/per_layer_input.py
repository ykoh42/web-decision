"""E4B v1 word and per-layer inputs lowered directly from the original formula."""

import torch
from safetensors import safe_open
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

TEXT = "model.language_model."
HIDDEN = 2560
WIDTH = 256
LAYERS = 42
WORD_SCALE = float(torch.tensor(HIDDEN**0.5, dtype=torch.bfloat16))


class WordInput(torch.nn.Module):
    def forward(self, selected_rows):
        return selected_rows * WORD_SCALE


class PerLayerInput(torch.nn.Module):
    """Calculate one layer without materializing all 42 per-layer projections."""

    def __init__(self, projection, norm_weight, eps):
        super().__init__()
        self.projection = torch.nn.Parameter(projection, requires_grad=False)
        self.norm = Gemma4RMSNorm(WIDTH, eps=eps).bfloat16().eval()
        self.norm.weight.data.copy_(norm_weight)

    def forward(self, hidden, identity_rows):
        # sqrt(256) is exactly representable in BF16.
        identity = identity_rows * WIDTH**0.5
        projected = torch.nn.functional.linear(hidden, self.projection)
        projected = projected * HIDDEN**-0.5
        return (self.norm(projected) + identity) * 2.0**-0.5


def load_per_layer_stage(base, layer, eps):
    if not isinstance(layer, int) or not 0 <= layer < LAYERS:
        raise ValueError("Invalid E4B layer")
    with safe_open(str(base), framework="pt", device="cpu") as source:
        projection = source.get_slice(TEXT + "per_layer_model_projection.weight")
        if (
            projection.get_shape() != [LAYERS * WIDTH, HIDDEN]
            or projection.get_dtype() != "BF16"
        ):
            raise ValueError("Unexpected E4B per-layer projection")
        weight = projection[layer * WIDTH : (layer + 1) * WIDTH]
        norm_weight = source.get_tensor(TEXT + "per_layer_projection_norm.weight")
    if norm_weight.shape != (WIDTH,) or norm_weight.dtype != torch.bfloat16:
        raise ValueError("Unexpected E4B per-layer norm")
    return PerLayerInput(weight, norm_weight, eps).eval()

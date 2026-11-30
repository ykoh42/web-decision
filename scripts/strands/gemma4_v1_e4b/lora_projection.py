"""Import one E4B v1 PEFT projection directly into TVM Relax."""

import hashlib
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

ADAPTER_SHA256 = "0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944"
HIDDEN = 2560


class QueryProjection(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = torch.nn.Linear(HIDDEN, width, bias=False)

    def forward(self, hidden):
        return self.q_proj(hidden)


class ProjectionWithAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, hidden):
        return self.model(hidden)


def load_projection(base_path, adapter_path, layer=0):
    """Load a query projection; caller must verify the base checkpoint."""
    if not isinstance(layer, int) or not 0 <= layer < 42:
        raise ValueError("Invalid E4B layer")
    adapter_path = Path(adapter_path)
    with adapter_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != ADAPTER_SHA256:
        raise ValueError("E4B v1 LoRA SHA-256 does not match the pinned upstream asset")
    with safe_open(str(base_path), framework="pt", device="cpu") as source:
        weight = source.get_tensor(
            f"model.language_model.layers.{layer}.self_attn.q_proj.weight"
        )
        expected = 4096 if layer % 6 == 5 else 2048
        if list(weight.shape) != [expected, HIDDEN] or weight.dtype != torch.bfloat16:
            raise ValueError("Unexpected E4B query weight")
        base = QueryProjection(expected).eval()
        base.q_proj.weight.data.copy_(weight.to(torch.float32))
    config = LoraConfig(
        r=48, lora_alpha=96, lora_dropout=0.05, target_modules=["q_proj"]
    )
    model = get_peft_model(base, config).eval()
    projection = model.base_model.model.q_proj
    with safe_open(str(adapter_path), framework="pt", device="cpu") as source:
        prefix = f"base_model.model.layers.{layer}.self_attn.q_proj"
        projection.lora_A.default.weight.data.copy_(
            source.get_tensor(prefix + ".lora_A.weight")
        )
        projection.lora_B.default.weight.data.copy_(
            source.get_tensor(prefix + ".lora_B.weight")
        )
    return ProjectionWithAdapter(model).eval()


def lower_projection(model):
    """Export the PEFT forward with dynamic token length and explicit weights."""
    length = torch.export.Dim("tokens", min=1)
    exported = torch.export.export(
        model,
        (torch.zeros(1, 3, HIDDEN),),
        dynamic_shapes=({1: length},),
        strict=False,
    )
    module = from_exported_program(
        exported, unwrap_unit_return_tuple=True, keep_params_as_input=True
    )
    module, parameters = relax.frontend.detach_params(module)
    return module, parameters["main"]

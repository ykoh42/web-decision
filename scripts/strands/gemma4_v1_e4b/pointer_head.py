"""Import the E4B v1 pointer head directly into TVM Relax."""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program

HEAD_SHA256 = "609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113"
HIDDEN = 2560
POINTER = 768


class PointerHead(torch.nn.Module):
    """The inference form of the pinned upstream LayerNorm pointer head."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(HIDDEN, eps=1e-5)
        self.q = torch.nn.Linear(HIDDEN, POINTER)
        self.k = torch.nn.Linear(HIDDEN, POINTER)

    def forward(self, decide, options):
        query = self.q(self.norm(decide)).unsqueeze(-1)
        keys = self.k(self.norm(options))
        return (keys @ query).squeeze(-1) * (POINTER**-0.5)


def load_head(path):
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != HEAD_SHA256:
        raise ValueError("E4B v1 head SHA-256 does not match the pinned upstream asset")
    head = PointerHead().eval()
    head.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return head


def lower_head(head):
    """Return a Relax module with dynamic option count and explicit weights."""
    count = torch.export.Dim("options", min=1)
    example = (torch.zeros(1, HIDDEN), torch.zeros(1, 3, HIDDEN))
    exported = torch.export.export(
        head,
        example,
        dynamic_shapes=(None, {1: count}),
        strict=False,
    )
    module = from_exported_program(
        exported, unwrap_unit_return_tuple=True, keep_params_as_input=True
    )
    module, parameters = relax.frontend.detach_params(module)
    return module, parameters["main"]

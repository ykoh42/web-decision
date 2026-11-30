"""Direct TVM import of E4B v1 position rotation with integer position inputs."""

import torch
from bf16_lowering import convert_round, convert_unpack, preserve_bf16
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
from tvm import relax
from tvm.relax.frontend.torch import from_exported_program


class RotaryInput(torch.nn.Module):
    def __init__(self, config, layer_type):
        super().__init__()
        original = Gemma4TextRotaryEmbedding(config)
        self.register_buffer(
            "inverse_frequency", getattr(original, f"{layer_type}_inv_freq")
        )
        self.scaling = getattr(original, f"{layer_type}_attention_scaling")

    def forward(self, positions):
        frequency = positions.unsqueeze(-1).float() * self.inverse_frequency
        angles = torch.cat((frequency, frequency), dim=-1)
        return (angles.cos() * self.scaling).bfloat16(), (
            angles.sin() * self.scaling
        ).bfloat16()


def lower_rotary(stage):
    count = torch.export.Dim("tokens", min=1)
    positions = torch.zeros(1, 3, dtype=torch.int32)
    shapes = ({1: count},)
    original = torch.export.export(
        stage.eval(), (positions,), dynamic_shapes=shapes, strict=False
    )
    transported = torch.export.export(
        preserve_bf16(original), (positions,), dynamic_shapes=shapes, strict=False
    )
    module = from_exported_program(
        transported,
        unwrap_unit_return_tuple=True,
        keep_params_as_input=True,
        custom_convert_map={
            "round_bf16_v1.default": convert_round,
            "unpack_bf16_v1.default": convert_unpack,
        },
    )
    module, parameters = relax.frontend.detach_params(module)
    return module, parameters["main"]

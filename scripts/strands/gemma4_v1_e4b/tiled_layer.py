"""CPU prototype for an E4B v1 LoRA decoder layer with tiled attention."""

import fcntl
from hashlib import file_digest
from pathlib import Path

import torch
import tvm
from bf16_lowering import lower_bf16_program
from lora_projection import ADAPTER_SHA256
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from query_tiled_attention import lower_attention_tile, query_tiles
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.gemma4.modeling_gemma4 import (
    Gemma4TextDecoderLayer,
    Gemma4TextRotaryEmbedding,
    apply_rotary_pos_emb,
)
from tvm import relax

CONFIG_PINS = {
    "config.json": "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4",
    "adapter_config.json": "0b9bf880b630441245e20eed71afb8a243cee13d7f0b7022c9e0d77bb267b7bc",
}
BASE_SHA256 = "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"


def verify_file(path, expected):
    with path.open("rb") as stream:
        if path.stat().st_size > 1024**3 and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected source hash: {path.name}")


def load_layer(base, adapter, index):
    """Load only one cached base layer and the verified model-specific adapter.

    The caller is responsible for verifying the full base checkpoint SHA-256.
    """
    base, adapter = Path(base), Path(adapter)
    verify_file(base / "config.json", CONFIG_PINS["config.json"])
    verify_file(adapter / "adapter_config.json", CONFIG_PINS["adapter_config.json"])
    verify_file(adapter / "adapter_model.safetensors", ADAPTER_SHA256)
    config = AutoConfig.from_pretrained(base, local_files_only=True).text_config
    config._attn_implementation = "eager"
    layer = Gemma4TextDecoderLayer(config, index).bfloat16().eval()
    prefix = f"model.language_model.layers.{index}."
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as source:
        weights = {
            name: source.get_tensor(prefix + name) for name in layer.state_dict()
        }
    if any(weight.dtype != torch.bfloat16 for weight in weights.values()):
        raise ValueError("Expected BF16 base layer weights")
    layer.load_state_dict(weights, strict=True)
    lora_config = LoraConfig.from_pretrained(adapter, local_files_only=True)
    lora_config.task_type = None
    model = get_peft_model(layer, lora_config).eval()
    prefix = f"base_model.model.layers.{index}."
    with safe_open(
        adapter / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as source:
        weights = {
            "base_model.model." + name.removeprefix(prefix): source.get_tensor(name)
            for name in source.keys()
            if name.startswith(prefix)
        }
    expected = 10 if layer.self_attn.is_kv_shared_layer else 14
    if len(weights) != expected or any(
        weight.dtype != torch.float32 for weight in weights.values()
    ):
        raise ValueError("Unexpected E4B LoRA layer inventory")
    result = set_peft_model_state_dict(model, weights)
    if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
        raise ValueError("Failed to load the full E4B LoRA layer")
    return config, model


class ProjectQkv(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.norm = block.input_layernorm
        self.attention = block.self_attn

    def forward(self, hidden, cosine, sine):
        hidden = self.norm(hidden)
        attention = self.attention
        shape = (*hidden.shape[:-1], -1, attention.head_dim)
        query = attention.q_norm(attention.q_proj(hidden).reshape(shape))
        query = apply_rotary_pos_emb(query, cosine, sine, unsqueeze_dim=2).transpose(
            1, 2
        )
        if attention.is_kv_shared_layer:
            return query
        key = attention.k_norm(attention.k_proj(hidden).reshape(shape))
        key = apply_rotary_pos_emb(key, cosine, sine, unsqueeze_dim=2).transpose(1, 2)
        value = attention.v_norm(attention.v_proj(hidden).reshape(shape)).transpose(
            1, 2
        )
        return query, key, value


class AttentionTail(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, hidden, per_layer, attended):
        block = self.block
        attended = block.self_attn.o_proj(attended.reshape(*hidden.shape[:-1], -1))
        hidden = hidden + block.post_attention_layernorm(attended)
        residual = block.mlp(block.pre_feedforward_layernorm(hidden))
        hidden = hidden + block.post_feedforward_layernorm(residual)
        residual = block.act_fn(block.per_layer_input_gate(hidden)) * per_layer
        residual = block.post_per_layer_input_norm(block.per_layer_projection(residual))
        return (hidden + residual) * block.layer_scalar


def import_stage(stage, inputs):
    tokens = torch.export.Dim("tokens", min=1)
    shapes = tuple({1: tokens} for _ in inputs)
    exported = torch.export.export(
        stage.eval(), inputs, dynamic_shapes=shapes, strict=False
    )
    module = lower_bf16_program(exported, inputs, shapes)
    module, params = relax.frontend.detach_params(module)
    return module, params["main"]


class CpuStage:
    def __init__(self, module, weights=()):
        with tvm.transform.PassContext(
            disabled_pass=["StaticPlanBlockMemory", "FuseOps"]
        ):
            self.vm = relax.VirtualMachine(
                relax.build(module, target="llvm"), tvm.cpu()
            )
        self.weights = [tvm.runtime.tensor(weight.numpy()) for weight in weights]

    def __call__(self, *values):
        arguments = [
            tvm.runtime.tensor(value.detach().float().numpy()) for value in values
        ]
        return self.vm["main"](*arguments, *self.weights)


class TiledLayer:
    """Run a complete prefill layer; shared KV is passed by its original producer."""

    def __init__(self, config, model, hidden, per_layer):
        self.block = model.get_base_model()
        self.attention = self.block.self_attn
        self.rotary = Gemma4TextRotaryEmbedding(config)
        positions = torch.arange(hidden.shape[1]).unsqueeze(0)
        cosine, sine = self.rotary(
            hidden, positions, layer_type=self.attention.layer_type
        )
        project = import_stage(ProjectQkv(self.block), (hidden, cosine, sine))
        self.project = CpuStage(*project)
        sliding = self.attention.layer_type == "sliding_attention"
        self.tile = CpuStage(lower_attention_tile(sliding, self.attention.head_dim))
        attended = torch.zeros(
            1, hidden.shape[1], 8, self.attention.head_dim, dtype=torch.bfloat16
        )
        self.tail = CpuStage(
            *import_stage(AttentionTail(self.block), (hidden, per_layer, attended))
        )

    def __call__(self, hidden, per_layer, shared=None, prefix=None):
        length = hidden.shape[1]
        if self.attention.is_kv_shared_layer:
            if shared is None or prefix is not None:
                raise ValueError("Shared KV producer is required")
            start = shared[0].shape[2] - length
        else:
            if shared is not None:
                raise ValueError("KV producer does not accept shared cache")
            start = 0 if prefix is None else prefix[0].shape[2]
        if length == 0 or start < 0:
            raise ValueError("Invalid active query positions")
        positions = torch.arange(start, start + length).unsqueeze(0)
        cosine, sine = self.rotary(
            hidden, positions, layer_type=self.attention.layer_type
        )
        projection = self.project(hidden, cosine, sine)
        if self.attention.is_kv_shared_layer:
            query, (key, value) = projection, shared
        else:
            query, key, value = projection
        query = torch.from_numpy(query.numpy())
        key = torch.from_numpy(key.numpy())
        value = torch.from_numpy(value.numpy())
        if prefix is not None:
            key = torch.cat((prefix[0], key), dim=2)
            value = torch.cat((prefix[1], value), dim=2)
        valid = tvm.runtime.tensor(
            torch.ones(1, key.shape[2], dtype=torch.int32).numpy()
        )
        chunks = []
        for part in query_tiles(length):
            offset = tvm.runtime.tensor(
                torch.tensor(start + part.start, dtype=torch.int32).numpy()
            )
            tile = self.tile.vm["main"](
                tvm.runtime.tensor(query[:, :, part].numpy()),
                tvm.runtime.tensor(key.numpy()),
                tvm.runtime.tensor(value.numpy()),
                valid,
                offset,
            )
            attended = torch.from_numpy(tile.numpy()).bfloat16()
            chunks.append(
                torch.from_numpy(
                    self.tail(hidden[:, part], per_layer[:, part], attended).numpy()
                ).bfloat16()
            )
        return torch.cat(chunks, dim=1), (key, value)

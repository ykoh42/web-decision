"""Check E4B v1 PEFT tensors against the base model's actual dimensions."""

from safetensors import safe_open

LAYERS = 42
SHARED_START = 24
RANK = 48
ALL_TARGETS = (
    "mlp.down_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "self_attn.o_proj",
    "self_attn.q_proj",
)
KV_TARGETS = ("self_attn.k_proj", "self_attn.v_proj")


def projection_keys(layer):
    if not 0 <= layer < LAYERS:
        raise ValueError("Invalid E4B layer")
    targets = ALL_TARGETS + (KV_TARGETS if layer < SHARED_START else ())
    return tuple(f"layers.{layer}.{target}" for target in targets)


def validate_projection(base, adapter, key, required):
    a = f"base_model.model.{key}.lora_A.weight"
    b = f"base_model.model.{key}.lora_B.weight"
    base_key = f"model.language_model.{key}.weight"
    required.update((a, b))
    if base_key not in base or a not in adapter or b not in adapter:
        raise ValueError(f"Missing projection weights: {key}")
    base_shape, base_dtype = base[base_key]
    if len(base_shape) != 2 or base_dtype != "BF16":
        raise ValueError(f"Unexpected base projection: {key}")
    outputs, inputs = base_shape
    if adapter[a] != ([RANK, inputs], "F32"):
        raise ValueError(f"Unexpected LoRA A shape: {key}")
    if adapter[b] != ([outputs, RANK], "F32"):
        raise ValueError(f"Unexpected LoRA B shape: {key}")


def validate_shapes(base, adapter):
    """Check all expected LoRA pairs; no model tensors are materialized."""
    required = set()
    for layer in range(LAYERS):
        for key in projection_keys(layer):
            validate_projection(base, adapter, key, required)
    if set(adapter) != required:
        raise ValueError("Unexpected or missing E4B v1 adapter tensor")
    return len(required) // 2


def read_shapes(path):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        return {
            key: (source.get_slice(key).get_shape(), source.get_slice(key).get_dtype())
            for key in source.keys()
        }

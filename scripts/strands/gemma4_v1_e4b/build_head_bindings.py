"""Map actual TVM pointer-head arguments to the pinned E4B v1 head file."""

import argparse
import hashlib
import json
from pathlib import Path

from pointer_head import load_head, lower_head
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("head", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite bindings")
    model = load_head(args.head)
    module, weights = lower_head(model)
    names = [str(value) for value in module["main"].params[2:]]
    tensors = load_file(str(args.head), device="cpu")
    candidates = {"p_" + name.replace(".", "_"): name for name in tensors}
    if len(names) != len(weights) or len(candidates) != len(tensors):
        raise ValueError("Pointer-head argument inventory is ambiguous")
    result = []
    for name, weight in zip(names, weights, strict=True):
        key = candidates[name]
        source = tensors[key]
        encoded = source.numpy().tobytes()
        if encoded != weight.numpy().tobytes():
            raise ValueError(f"Pointer-head tensor mismatch: {key}")
        result.append(
            {
                "argument": name,
                "source": "head",
                "tensor": key,
                "source_shape": list(source.shape),
                "source_dtype": str(source.dtype),
                "graph_shape": list(weight.shape),
                "graph_dtype": str(weight.dtype),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        )
    if len(result) != len(tensors):
        raise ValueError("Not every original pointer-head tensor is used")
    with args.output.open("x") as stream:
        json.dump(
            {
                "head": result,
                "head_ir_sha256": hashlib.sha256(module.script().encode()).hexdigest(),
                "scope": "experimental; not a published graph",
            },
            stream,
            indent=2,
        )
        stream.write("\n")
    print(json.dumps({"status": "complete", "head_parameters": len(result)}))


if __name__ == "__main__":
    main()

"""Save one exact upstream E4B layer fixture without starting a GPU."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from real_questions_probe import prepare_cases
from reference_provenance import reference_provenance
from streamed_mask import streamed_mask
from tiled_layer import load_layer
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite the fixture")
    torch.set_num_threads(2)
    provenance = reference_provenance()
    config, layer = load_layer(args.base, args.checkpoint / "lora", 0)
    case = prepare_cases(args.base, args.checkpoint, config)[0]
    hidden = case["original"]
    per_layer = case["per_layer"][:, :, 0]
    positions = torch.arange(hidden.shape[1]).unsqueeze(0)
    cosine, sine = Gemma4TextRotaryEmbedding(config)(
        hidden, positions, layer_type="sliding_attention"
    )
    expected = layer(
        hidden,
        per_layer,
        position_embeddings=(cosine, sine),
        attention_mask=streamed_mask(0, hidden.shape[1], True),
        shared_kv_states={},
        position_ids=positions,
    )
    args.output.mkdir()
    files = {}
    for name, tensor in (
        ("hidden", hidden),
        ("per_layer", per_layer),
        ("cosine", cosine),
        ("sine", sine),
        ("expected", expected),
    ):
        array = tensor.float().contiguous().numpy()
        payload = array.astype("<f4", copy=False).tobytes()
        (args.output / f"{name}.bin").write_bytes(payload)
        files[name] = {
            "file": f"{name}.bin",
            "shape": list(array.shape),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    report = {
        "status": "complete",
        "request_sha256": case["request_sha256"],
        "tokens": case["tokens"],
        "original_reference": provenance,
        "base_full_sha_verified_this_run": False,
        "files": files,
        "scope": "one original streamed PyTorch BF16 layer; no full engine or GPU",
    }
    (args.output / "fixture.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Capture an independently pinned, original-PyTorch E4B v1 layer-streaming reference.

The run reconstructs the original forward one layer at a time to reduce memory.
It is not the complete upstream engine, and it does not measure browser behavior.
Run one or more explicit --case values, or --all; the 255-choice case is lengthy.
"""

import argparse
import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

from e4b_full_reference import (
    BASE_REVISION,
    MODEL_REVISION,
    UPSTREAM_REVISION,
    select_cases,
    sha256,
    verify_assets,
    verify_source,
    verify_versions,
)

ROOT = Path(__file__).resolve().parents[3]


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return value
    if sys.platform.startswith("linux"):
        return value * 1024
    raise ValueError(f"Unknown peak RSS unit on {sys.platform}")


def request_digest(request):
    data = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def prepare_rows(selected, tokenizer, config, max_length, base, load_embeddings):
    from strands_decider.prompting import (
        fit_window,
        option_token_index,
        render_question,
        render_state,
    )
    from strands_decider.schema import SystemOneRequest

    rows = []
    for case in selected:
        request = SystemOneRequest.model_validate(case["request"])
        if request.images:
            raise ValueError("Pinned v1 text engine does not accept images")
        rendered = [render_question(q) for q in request.questions.values()]
        state, questions, offsets = fit_window(
            tokenizer,
            render_state(request.state),
            [question.text for question in rendered],
            max_length,
        )
        for (name, _), question, ids, spans in zip(
            request.questions.items(), rendered, questions, offsets, strict=True
        ):
            tokens = state + ids
            positions = [
                len(state) + i
                for i in option_token_index(spans, question.option_spans, 0)
            ]
            hidden, per_layer = load_embeddings(base, config, tokens)
            rows.append(
                {
                    "case": case["name"],
                    "name": name,
                    "requestSha256": request_digest(case["request"]),
                    "question": question,
                    "tokens": tokens,
                    "positions": positions,
                    "hidden": hidden,
                    "perLayer": per_layer,
                    "shared": {},
                }
            )
    return rows


def verify_producer():
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, env=environment
        ).strip()

    if git("status", "--porcelain"):
        raise ValueError("Reference producer must come from a clean committed checkout")
    names = (
        "e4b_streamed_reference.py",
        "e4b_full_reference.py",
        "streamed_decoder_probe.py",
        "streamed_mask.py",
        "tiled_layer.py",
        "lora_projection.py",
        "pointer_head.py",
    )
    paths = {name: sha256(Path(__file__).parent / name) for name in names}
    return {"commit": git("rev-parse", "HEAD"), "filesSha256": paths}


def run(args):
    producer = verify_producer()
    verify_source(args.upstream)
    raw = args.requests.read_bytes()
    selected = select_cases(raw, [] if args.all else args.case)
    assets = verify_assets(args.checkpoint, args.base)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(args.upstream / "src"))
    import peft
    import pydantic
    import tokenizers
    import torch
    import transformers
    from safetensors import safe_open
    from strands_decider.modeling import apply_temperature, masked_log_softmax
    from strands_decider.prompting import to_answer
    from streamed_decoder_probe import (
        TEXT,
        load_embeddings,
        original_layer,
        original_score,
    )
    from tiled_layer import load_layer
    from tokenizers import Tokenizer
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "pydantic": pydantic.__version__,
        "tokenizers": tokenizers.__version__,
    }
    verify_versions(versions)
    torch.set_num_threads(args.threads)
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    model_config = json.loads(
        (args.checkpoint / "strands_decider_config.json").read_text()
    )
    max_length = args.max_length or model_config["max_length"]
    with torch.inference_mode():
        config, layer = load_layer(args.base, args.checkpoint / "lora", 0)
        rows = prepare_rows(
            selected, tokenizer, config, max_length, args.base, load_embeddings
        )
        print(json.dumps({"status": "started", "rows": len(rows)}), flush=True)
        for index in range(config.num_hidden_layers):
            if index:
                config, layer = load_layer(args.base, args.checkpoint / "lora", index)
            for row in rows:
                row["hidden"] = original_layer(
                    layer,
                    config,
                    row["hidden"],
                    row["perLayer"][:, :, index],
                    0,
                    None,
                    row["shared"],
                )
            print(
                json.dumps(
                    {
                        "layer": index,
                        "maxRssBytes": peak_rss_bytes(),
                    }
                ),
                flush=True,
            )
            del layer
            gc.collect()
        with safe_open(
            args.base / "model.safetensors", framework="pt", device="cpu"
        ) as weights:
            norm = (
                Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                .bfloat16()
                .eval()
            )
            norm.load_state_dict({"weight": weights.get_tensor(TEXT + "norm.weight")})
        results = []
        for row in rows:
            logits = original_score(
                args.checkpoint / "head.safetensors",
                norm(row["hidden"]),
                row["positions"],
            )
            question = row["question"]
            temperature = model_config["temperature_by_kind"].get(
                question.kind, model_config["temperature"]
            )
            slots = torch.tensor([len(row["positions"])])
            probabilities = (
                masked_log_softmax(apply_temperature(logits, temperature), slots)
                .exp()[0]
                .tolist()
            )
            answer = to_answer(
                question,
                probabilities,
                ordinal_smoothing=model_config["ordinal_smoothing"],
            )
            results.append(
                {
                    "case": row["case"],
                    "name": row["name"],
                    "requestSha256": row["requestSha256"],
                    "tokens": row["tokens"],
                    "positions": row["positions"],
                    "logits": logits[0].tolist(),
                    "answer": answer.model_dump(),
                }
            )
    return {
        "status": "completed-pinned-original-layer-stream",
        "scope": "Reconstructed per-question original PyTorch BF16 layers and FP32 pointer head; not a full engine or prefix-cache test.",
        "checkpointRevision": MODEL_REVISION,
        "baseRevision": BASE_REVISION,
        "upstreamRevision": UPSTREAM_REVISION,
        "checkpointSha256": assets,
        "requestsSha256": hashlib.sha256(raw).hexdigest(),
        "selectedCases": [case["name"] for case in selected],
        "maxLength": max_length,
        "device": "cpu",
        "torsoDtype": "torch.bfloat16",
        "producer": producer,
        "versions": versions,
        "maxRssBytes": peak_rss_bytes(),
        "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", action="append")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace reference output: {args.output}")
    if args.threads < 1 or (args.max_length is not None and args.max_length < 1):
        raise ValueError("Thread count and explicit max length must be positive")
    evidence = run(args)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(evidence, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()

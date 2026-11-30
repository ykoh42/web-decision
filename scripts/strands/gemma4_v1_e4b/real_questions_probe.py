"""Three real request shapes, evaluated using streamed original and TVM layers.

This is not an end-to-end public library or monolithic upstream engine test.
"""

import gc
import hashlib
import json
import os
import resource
from pathlib import Path

import torch
from reference_provenance import reference_provenance
from safetensors import safe_open
from strands_decider.modeling import apply_temperature, masked_log_softmax
from strands_decider.prompting import (
    fit_window,
    option_token_index,
    render_question,
    render_state,
    to_answer,
)
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion
from streamed_decoder_probe import (
    TEXT,
    load_embeddings,
    original_layer,
    original_score,
    score,
)
from tiled_layer import (
    BASE_SHA256,
    CpuStage,
    TiledLayer,
    import_stage,
    load_layer,
    verify_file,
)
from transformers import AutoTokenizer
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

FILES = {
    "tokenizer.json": "30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd",
    "tokenizer_config.json": "3ab5c7b94dc97d65ca7064496fa69b88ff875378e1cb7ee3e43070c3a8170999",
    "strands_decider_config.json": "f2620549fc4f6533f58bef44de2e3d7a5d503b3d590f291965c7560006bd028b",
}
STATE = "The customer was charged twice for one order."
QUESTIONS = {
    "route": ChoiceQuestion(
        instructions="Which team should review this?",
        criteria={"billing": "Payment issues", "support": "Other issues"},
    ),
    "duplicate": NoulQuestion(instructions="Was the customer charged twice?"),
    "severity": ScoreQuestion(
        instructions="How severe is this issue?", criteria=["low", "medium", "high"]
    ),
}


def request_sha256(question, tokens, positions):
    request = {
        "state": STATE,
        "question": question.model_dump(),
        "tokens": tokens,
        "positions": positions,
    }
    return hashlib.sha256(
        json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def prepare_cases(base, checkpoint, config):
    for name, digest in FILES.items():
        verify_file(checkpoint / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True
    ).backend_tokenizer
    rendered = [render_question(question) for question in QUESTIONS.values()]
    model_config = json.loads((checkpoint / "strands_decider_config.json").read_text())
    state, questions, offsets = fit_window(
        tokenizer,
        render_state(STATE),
        [item.text for item in rendered],
        model_config["max_length"],
    )
    result = []
    for (name, question), item, ids, offsets_row in zip(
        QUESTIONS.items(), rendered, questions, offsets, strict=True
    ):
        tokens = state + ids
        positions = [
            len(state) + offset
            for offset in option_token_index(offsets_row, item.option_spans, 0)
        ]
        hidden, per_layer = load_embeddings(base, config, tokens)
        digest = request_sha256(question, tokens, positions)
        result.append(
            {
                "name": name,
                "rendered": item,
                "original": hidden,
                "actual": hidden.clone(),
                "per_layer": per_layer,
                "shared_original": {},
                "shared_actual": {},
                "positions": positions,
                "request_sha256": digest,
                "tokens": len(tokens),
            }
        )
    return result


def run_layers(base, adapter, config, cases):
    for index in range(config.num_hidden_layers):
        config, original = load_layer(base, adapter, index)
        attention = original.get_base_model().self_attn
        for number, case in enumerate(cases):
            inputs = case["per_layer"][:, :, index]
            case["original"] = original_layer(
                original,
                config,
                case["original"],
                inputs,
                0,
                None,
                case["shared_original"],
            )
            if number == 0:
                candidate = TiledLayer(config, original, case["actual"], inputs)
            if attention.is_kv_shared_layer:
                case["actual"], _ = candidate(
                    case["actual"],
                    inputs,
                    shared=case["shared_actual"][attention.layer_type],
                )
            else:
                case["actual"], active = candidate(case["actual"], inputs)
                if attention.store_full_length_kv:
                    case["shared_actual"][attention.layer_type] = active
        print(
            json.dumps(
                {
                    "layer": index,
                    "rss_peak_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                }
            ),
            flush=True,
        )
        del candidate, original
        gc.collect()
    return config


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    provenance = reference_provenance()
    base, checkpoint = (
        Path(os.environ["E4B_BASE_DIR"]),
        Path(os.environ["E4B_CHECKPOINT_DIR"]),
    )
    adapter, head = checkpoint / "lora", checkpoint / "head.safetensors"
    verify_file(base / "model.safetensors", BASE_SHA256)
    config, initial = load_layer(base, adapter, 0)
    del initial
    cases = prepare_cases(base, checkpoint, config)
    model_config = json.loads((checkpoint / "strands_decider_config.json").read_text())
    print(
        json.dumps(
            {
                "status": "started",
                "reference": provenance,
                "cases": [
                    {key: case[key] for key in ("name", "request_sha256", "tokens")}
                    for case in cases
                ],
            }
        ),
        flush=True,
    )
    config = run_layers(base, adapter, config, cases)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as weights:
        norm = (
            Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps).bfloat16().eval()
        )
        norm.load_state_dict({"weight": weights.get_tensor(TEXT + "norm.weight")})
    final = CpuStage(*import_stage(norm, (cases[0]["actual"],)))
    answers = []
    for case in cases:
        expected = norm(case["original"])
        actual = torch.from_numpy(final(case["actual"]).numpy()).bfloat16()
        original_logits = original_score(head, expected, case["positions"])
        actual_logits = score(head, actual, case["positions"])
        temperature = model_config["temperature_by_kind"][case["rendered"].kind]
        slots = torch.tensor([len(case["positions"])])
        original_probs = (
            masked_log_softmax(apply_temperature(original_logits, temperature), slots)
            .exp()[0]
            .tolist()
        )
        actual_probs = (
            masked_log_softmax(apply_temperature(actual_logits, temperature), slots)
            .exp()[0]
            .tolist()
        )
        original_answer = to_answer(
            case["rendered"],
            original_probs,
            ordinal_smoothing=model_config["ordinal_smoothing"],
        )
        actual_answer = to_answer(
            case["rendered"],
            actual_probs,
            ordinal_smoothing=model_config["ordinal_smoothing"],
        )
        answers.append(
            {
                "name": case["name"],
                "request_sha256": case["request_sha256"],
                "tokens": case["tokens"],
                "original_logits": original_logits.tolist(),
                "tvm_logits": actual_logits.tolist(),
                "original_answer": original_answer.model_dump(),
                "tvm_answer": actual_answer.model_dump(),
                "hidden_max_delta": (expected.float() - actual.float())
                .abs()
                .max()
                .item(),
            }
        )
    model_id = "StrandsAgents/strands-decider-E4B-gemma4-v1-2610"
    usage = {
        "input_tokens": sum(case["tokens"] for case in cases),
        "output_tokens": len(cases),
    }
    original_response = {
        "model": model_id,
        "answers": {case["name"]: case["original_answer"] for case in answers},
        "usage": usage,
    }
    actual_response = {
        "model": model_id,
        "answers": {case["name"]: case["tvm_answer"] for case in answers},
        "usage": usage,
    }
    print(
        json.dumps(
            {
                "status": "complete",
                "scope": "streamed original versus TVM layers; not public API",
                "answers": answers,
                "original_response": original_response,
                "tvm_response": actual_response,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()

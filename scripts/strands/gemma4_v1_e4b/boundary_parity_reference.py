"""Run upstream v1 request preparation with deterministic model outputs on CPU."""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import torch
from strands_decider.infer import EngineConfig, SystemOneEngine
from strands_decider.prompting import (
    option_token_index,
    render_question,
    render_state,
)
from strands_decider.schema import NoulQuestion, SystemOneRequest
from tokenizers import Tokenizer


def exact_state(tokenizer, total):
    question = render_question(NoulQuestion(instructions="Check"))
    q_length = len(tokenizer.encode(question.text, add_special_tokens=False).ids)
    low, high = 0, total
    while low <= high:
        middle = (low + high) // 2
        state = " token" * middle
        count = (
            len(tokenizer.encode(render_state(state), add_special_tokens=True).ids)
            + q_length
        )
        if count == total:
            return state
        if count < total:
            low = middle + 1
        else:
            high = middle - 1
    raise ValueError(f"Unable to construct {total} tokens")


def compare_batches(engine, captured):
    state = "A customer asks a question."
    questions = {
        f"question-{i}": {
            "type": "noul",
            "instructions": f"Check {i}: " + "more " * (i % 7),
        }
        for i in range(33)
    }
    batch = {}
    for budget in (0, 300):
        for prefix in (True, False):
            engine.cfg.max_batch_tokens = budget or None
            engine.cfg.use_prefix_cache = prefix
            captured.clear()
            response = engine.evaluate(
                SystemOneRequest(state=state, questions=questions)
            )
            batch[f"{budget}:{int(prefix)}"] = {
                "calls": list(captured),
                "response": response.model_dump(),
            }
    return batch


def run(checkpoint):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    engine = object.__new__(SystemOneEngine)
    engine.tok = SimpleNamespace(backend_tokenizer=tokenizer)
    engine.model = SimpleNamespace(
        config=SimpleNamespace(max_length=4096, ordinal_smoothing=0.1)
    )
    engine.cfg = EngineConfig(
        device="cpu", model_name="strands-decider-e4b-gemma4-v1-2610"
    )
    engine._tok_lock = threading.Lock()
    engine._prefix_cache_unforkable = False
    captured = []

    def score(state, questions, n_slots, kinds, offsets, rendered, shared):
        captured.append(
            {
                "state": state,
                "questions": [
                    {
                        "ids": ids,
                        "optionIndices": option_token_index(
                            offsets[i], rendered[i].option_spans, 0
                        ),
                        "answerIndex": len(ids) - 1,
                    }
                    for i, ids in enumerate(questions)
                ],
                "shared": shared,
            }
        )
        probs = torch.zeros((len(questions), max(n_slots)), dtype=torch.float32)
        for index, size in enumerate(n_slots):
            probs[index, :size] = 1 / size
        prefixes = 1 if shared else len(questions)
        return probs, len(state) * prefixes + sum(len(q) for q in questions)

    def shared(state, questions, slots, kinds, offsets, *, rendered):
        return score(state, questions, slots, kinds, offsets, rendered, True)

    def separate(state, questions, slots, kinds, offsets, *, rendered):
        return score(state, questions, slots, kinds, offsets, rendered, False)

    engine._slot_probs_shared_prefix = shared
    engine._slot_probs_batched = separate
    batch = compare_batches(engine, captured)
    engine.cfg.max_batch_tokens = None
    engine.cfg.use_prefix_cache = True
    criteria = {f"option-{i}": None for i in range(255)}
    captured.clear()
    choice = engine.evaluate(
        SystemOneRequest(
            state="",
            questions={
                "q": {"type": "choice", "instructions": "Pick", "criteria": criteria}
            },
        )
    )
    choice_255 = {"calls": list(captured), "response": choice.model_dump()}
    try:
        SystemOneRequest(
            state="",
            questions={
                "q": {
                    "type": "choice",
                    "instructions": "Pick",
                    "criteria": {**criteria, "extra": None},
                }
            },
        )
    except ValueError:
        choice_256_rejected = True
    else:
        choice_256_rejected = False
    boundaries = {}
    for window, total in (
        (4096, 4095),
        (4096, 4096),
        (4096, 4097),
        (32768, 32767),
        (32768, 32768),
        (32768, 32769),
    ):
        engine.model.config.max_length = window
        state = exact_state(tokenizer, total)
        captured.clear()
        try:
            response = engine.evaluate(
                SystemOneRequest(
                    state=state,
                    questions={"q": {"type": "noul", "instructions": "Check"}},
                )
            )
        except ValueError:
            boundaries[f"{window}:{total}"] = {"state": state, "accepted": False}
        else:
            boundaries[f"{window}:{total}"] = {
                "state": state,
                "accepted": True,
                "calls": list(captured),
                "response": response.model_dump(),
            }
    return {
        "batch": batch,
        "choice255": choice_255,
        "choice256Rejected": choice_256_rejected,
        "boundaries": boundaries,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]))))

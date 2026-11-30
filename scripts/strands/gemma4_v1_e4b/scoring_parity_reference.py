"""Evaluate raw float32 logits with the pinned Strands v1 CPU scoring path."""

import json
import sys

import torch
from strands_decider.modeling import apply_temperature, masked_log_softmax
from strands_decider.prompting import render_question, render_state, to_answer
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion

with open(sys.argv[1], encoding="utf8") as stream:
    CONFIG = json.load(stream)
TEMPERATURES = CONFIG["temperature_by_kind"]


def evaluate(case):
    kind = case["type"]
    logits = torch.tensor([case["logits"]], dtype=torch.float32)
    count = logits.shape[1]
    temperature = torch.tensor([TEMPERATURES[kind]], dtype=torch.float32)
    probabilities = (
        masked_log_softmax(
            apply_temperature(logits, temperature), torch.tensor([count])
        )
        .exp()[0]
        .tolist()
    )
    if kind == "noul":
        question = NoulQuestion(instructions="Check")
    elif kind == "choice":
        question = ChoiceQuestion(
            instructions="Choose", criteria={f"option-{i}": None for i in range(count)}
        )
    else:
        question = ScoreQuestion(
            instructions="Rate", criteria=[f"level-{i}" for i in range(count)]
        )
    answer = to_answer(
        render_question(question),
        probabilities,
        ordinal_smoothing=CONFIG["ordinal_smoothing"],
    )
    return {"probabilities": probabilities, "answer": answer.model_dump()}


def edge_cases():
    cases = {
        "negativeInfinity": [0, float("-inf")],
        "allNegativeInfinity": [float("-inf"), float("-inf")],
        "positiveInfinity": [0, float("inf")],
        "nan": [0, float("nan")],
        "finiteOverflow": [0, torch.finfo(torch.float32).max],
        "finiteUnderflow": [0, -1e30],
    }
    results = {}
    for name, values in cases.items():
        logits = torch.tensor([values], dtype=torch.float32)
        temperature = torch.tensor(
            [0.5 if name == "finiteOverflow" else TEMPERATURES["noul"]],
            dtype=torch.float32,
        )
        probabilities = masked_log_softmax(
            apply_temperature(logits, temperature), torch.tensor([2])
        ).exp()[0]
        results[name] = (
            probabilities.tolist()
            if bool(torch.isfinite(probabilities).all())
            else None
        )
    return results


if __name__ == "__main__":
    rows = [evaluate(case) for case in json.load(sys.stdin)]
    special_state = render_state(
        {
            "nan": float("nan"),
            "inf": float("inf"),
            "negative": float("-inf"),
            "negativeZero": -0.0,
        }
    )
    print(
        json.dumps({"rows": rows, "edges": edge_cases(), "specialState": special_state})
    )

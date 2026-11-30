"""Render and tokenize supplied texts with the pinned upstream v1 implementation."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

from strands_decider.prompting import (
    fit_window,
    option_token_index,
    render_question,
    render_state,
    to_answer,
)
from strands_decider.schema import ChoiceQuestion, NoulQuestion
from tokenizers import Tokenizer


def run(checkpoint, texts):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    rows = []
    for text in texts:
        question = render_question(
            ChoiceQuestion(
                instructions=text, criteria={"first": text, "second": "other"}
            )
        )
        state, questions, offsets = fit_window(
            tokenizer, render_state(text), [question.text], 4096
        )
        options = option_token_index(offsets[0], question.option_spans, 0)
        rows.append(
            {
                "ids": state + questions[0],
                "options": [len(state) + index for index in options],
            }
        )
    first = render_question(
        ChoiceQuestion(instructions="Pick", criteria={"10": None, "2": None})
    )
    second = render_question(NoulQuestion(instructions="Check"))
    answers = {
        "10": to_answer(first, [0.5, 0.5]).model_dump(),
        "2": to_answer(second, [0.5, 0.5]).model_dump(),
    }
    return {
        "tokenizersVersion": version("tokenizers"),
        "rows": rows,
        "orderedAnswers": answers,
        "answerKeys": list(answers),
        "choiceKeys": list(answers["10"]["probabilities"]),
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), json.load(sys.stdin))))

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
)
from strands_decider.schema import ChoiceQuestion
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
    return {"tokenizersVersion": version("tokenizers"), "rows": rows}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), json.load(sys.stdin))))

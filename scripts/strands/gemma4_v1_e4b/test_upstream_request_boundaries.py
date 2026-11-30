"""Pin upstream E4B v1 request/token boundaries; this does not test a package."""

import hashlib
import os
import unittest
from pathlib import Path

from strands_decider.prompting import (
    fit_window,
    option_token_index,
    render_question,
    render_state,
)
from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion
from tokenizers import Tokenizer

TOKENIZER_SHA256 = "30383f3ce90a169cbabe9eb3da7bb77988bf906aad2e59184b378f5470ec4dbd"


@unittest.skipUnless(os.getenv("E4B_CHECKPOINT_DIR"), "Pinned E4B tokenizer required")
class UpstreamBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["E4B_CHECKPOINT_DIR"]) / "tokenizer.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
            raise ValueError("Unexpected E4B tokenizer")
        cls.tokenizer = Tokenizer.from_file(str(path))

    def test_choice_and_score_slot_edges_keep_every_option_position(self):
        questions = [
            ChoiceQuestion(
                instructions="Choose",
                criteria={f"option-{i}": None for i in range(count)},
            )
            for count in (2, 24, 255)
        ] + [
            ScoreQuestion(
                instructions="Rate", criteria=[f"level-{i}" for i in range(count)]
            )
            for count in (2, 10)
        ]
        for question in questions:
            rendered = render_question(question)
            _, ids, offsets = fit_window(
                self.tokenizer, render_state(""), [rendered.text], 4096
            )
            positions = option_token_index(offsets[0], rendered.option_spans, 0)
            with self.subTest(kind=question.type, count=rendered.n_slots):
                self.assertEqual(len(positions), rendered.n_slots)
                self.assertEqual(positions, sorted(set(positions)))
                self.assertTrue(
                    all(0 <= position < len(ids[0]) for position in positions)
                )

    def test_upstream_schema_rejects_out_of_range_question_shapes(self):
        for count in (1, 256):
            with (
                self.subTest(kind="choice", count=count),
                self.assertRaises(ValueError),
            ):
                ChoiceQuestion(
                    instructions="Choose",
                    criteria={f"option-{i}": None for i in range(count)},
                )
        for count in (1, 11):
            with self.subTest(kind="score", count=count), self.assertRaises(ValueError):
                ScoreQuestion(
                    instructions="Rate", criteria=[f"level-{i}" for i in range(count)]
                )

    def test_window_edges_and_explicit_larger_window(self):
        question = render_question(NoulQuestion(instructions="Check"))
        q_length = len(
            self.tokenizer.encode(question.text, add_special_tokens=False).ids
        )

        def state_for(total):
            low, high = 0, total
            while low <= high:
                middle = (low + high) // 2
                state = render_state(" token" * middle)
                count = (
                    len(self.tokenizer.encode(state, add_special_tokens=True).ids)
                    + q_length
                )
                if count == total:
                    return state
                if count < total:
                    low = middle + 1
                else:
                    high = middle - 1
            self.fail(f"Could not construct an exact {total}-token fixture")

        for total in (4095, 4096):
            state, questions, _ = fit_window(
                self.tokenizer, state_for(total), [question.text], 4096
            )
            self.assertEqual(len(state) + len(questions[0]), total)
        with self.assertRaisesRegex(ValueError, "exceeds the context window"):
            fit_window(self.tokenizer, state_for(4097), [question.text], 4096)
        state, questions, _ = fit_window(
            self.tokenizer, state_for(4097), [question.text], 4097
        )
        self.assertEqual(len(state) + len(questions[0]), 4097)


if __name__ == "__main__":
    unittest.main()

"""Test numerical reporting and strict coverage for the original comparison."""

import copy
import hashlib
import json
import unittest

import e4b_compare_reference as compare
import e4b_full_reference as pins
import e4b_streamed_reference as stream


class Comparison(unittest.TestCase):
    def setUp(self):
        self.request = {
            "state": "evidence",
            "questions": {
                "route": {"type": "choice", "criteria": {"a": None, "b": None}},
                "yes": {"type": "noul", "instructions": "check"},
                "rate": {"type": "score", "criteria": ["low", "high"]},
            },
        }
        self.request_bytes = json.dumps(
            [{"name": "case", "request": self.request}]
        ).encode()
        answers = {
            "route": {
                "type": "choice",
                "choice": "a",
                "probabilities": {"a": 0.6, "b": 0.4},
                "confidence": 0.2,
            },
            "yes": {"type": "noul", "noul": 0.9},
            "rate": {
                "type": "score",
                "score": 0.5,
                "probabilities": {"0": 0.5, "1": 0.5},
                "legend": {"0": "low", "1": "high"},
                "confidence": 0.2,
            },
        }
        self.reference = {
            "status": "completed-pinned-original-layer-stream",
            "checkpointRevision": pins.MODEL_REVISION,
            "baseRevision": pins.BASE_REVISION,
            "upstreamRevision": pins.UPSTREAM_REVISION,
            "requestsSha256": hashlib.sha256(self.request_bytes).hexdigest(),
            "checkpointSha256": {
                "base/model.safetensors": pins.BASE_SHA256,
                **pins.PINS,
            },
            "rows": [
                {
                    "case": "case",
                    "name": name,
                    "requestSha256": stream.request_digest(self.request),
                    "answer": answer,
                }
                for name, answer in answers.items()
            ],
        }
        self.capture = {
            "cases": [
                {
                    "name": "case",
                    "response": {
                        "model": compare.MODEL_ID,
                        "answers": copy.deepcopy(answers),
                    },
                }
            ]
        }

    def measured(self):
        return compare.measure(self.request_bytes, [self.reference], self.capture)

    def test_measures_differences_without_release_decision(self):
        answers = self.capture["cases"][0]["response"]["answers"]
        answers["route"].update(
            choice="b", probabilities={"a": 0.59, "b": 0.41}, confidence=0.18
        )
        answers["yes"]["noul"] = 0.8
        answers["rate"]["score"] = 0.7
        result = self.measured()
        self.assertEqual(result["status"], "measured-not-release-approved")
        self.assertFalse(result["releaseApproved"])
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["choiceChanges"], 1)
        self.assertAlmostEqual(result["maxProbabilityDifference"], 0.1)
        self.assertAlmostEqual(result["medianProbabilityDifference"], 0.01)
        self.assertAlmostEqual(result["p95ProbabilityDifference"], 0.1)
        self.assertAlmostEqual(result["meanQuestionMaxProbabilityDifference"], 0.11 / 3)
        self.assertAlmostEqual(result["maxScoreDifference"], 0.2)
        self.assertAlmostEqual(result["maxConfidenceDifference"], 0.02)

    def test_rejects_missing_questions_and_mismatched_source(self):
        del self.capture["cases"][0]["response"]["answers"]["route"]
        with self.assertRaises((KeyError, ValueError)):
            self.measured()
        self.capture["cases"][0]["response"]["answers"]["route"] = self.reference[
            "rows"
        ][0]["answer"]
        self.reference["checkpointSha256"]["head.safetensors"] = "wrong"
        with self.assertRaisesRegex(ValueError, "asset hash"):
            self.measured()

    def test_rejects_nan_wrong_labels_and_duplicate_cases(self):
        answers = self.capture["cases"][0]["response"]["answers"]
        answers["yes"]["noul"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.measured()
        answers["yes"]["noul"] = 0.9
        answers["route"]["probabilities"] = {"x": 0.6, "y": 0.4}
        with self.assertRaisesRegex(ValueError, "labels"):
            self.measured()
        self.capture["cases"].append(self.capture["cases"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.measured()


if __name__ == "__main__":
    unittest.main()

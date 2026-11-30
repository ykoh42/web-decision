"""Measure original E4B v1 and browser answer differences without selecting a policy.

Browser capture input: {"cases": [{"name": <fixture name>, "response": <systemOne result>}, ...]}.
Each supplied reference must be the successful output of e4b_streamed_reference.py.
This diagnostic reports measurements; it does not approve a release.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from e4b_full_reference import (
    BASE_REVISION,
    BASE_SHA256,
    MODEL_REVISION,
    PINS,
    UPSTREAM_REVISION,
)
from e4b_streamed_reference import request_digest

MODEL_ID = "strands-decider-e4b-gemma4-v1-2610"


def finite(value, context):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Expected finite number at {context}")
    return float(value)


def probability(value, context):
    value = finite(value, context)
    if not 0 <= value <= 1:
        raise ValueError(f"Expected probability in [0, 1] at {context}")
    return value


def distribution_differences(original, actual, context):
    expected_probs = original.get("probabilities")
    actual_probs = actual.get("probabilities")
    if not isinstance(expected_probs, dict) or not isinstance(actual_probs, dict):
        raise ValueError(f"Missing option probabilities at {context}")
    if not expected_probs or set(expected_probs) != set(actual_probs):
        raise ValueError(f"Option labels differ at {context}")
    return {
        label: abs(
            probability(expected_probs[label], context)
            - probability(actual_probs[label], context)
        )
        for label in expected_probs
    }


def choice_differences(original, actual, labels, context):
    expected, observed = original.get("choice"), actual.get("choice")
    if expected not in labels or observed not in labels:
        raise ValueError(f"Unknown chosen label at {context}")
    return {
        "originalChoice": expected,
        "browserChoice": observed,
        "choiceChanged": expected != observed,
    }


def score_differences(original, actual, context):
    if original.get("legend") != actual.get("legend"):
        raise ValueError(f"Score legend differs at {context}")
    return {
        "scoreDifference": abs(
            finite(original.get("score"), context)
            - finite(actual.get("score"), context)
        )
    }


def differences(original, actual, context):
    if not isinstance(original, dict) or not isinstance(actual, dict):
        raise ValueError(f"Expected answer object at {context}")
    kind = original.get("type")
    if kind not in ("choice", "noul", "score") or actual.get("type") != kind:
        raise ValueError(f"Answer kind mismatch at {context}")
    result = {"type": kind}
    if kind == "noul":
        expected = probability(original.get("noul"), context + ".original.noul")
        observed = probability(actual.get("noul"), context + ".browser.noul")
        result["probabilityDifferences"] = {"true": abs(expected - observed)}
        return result
    probabilities = distribution_differences(original, actual, context)
    result["probabilityDifferences"] = probabilities
    result["confidenceDifference"] = abs(
        probability(original.get("confidence"), context)
        - probability(actual.get("confidence"), context)
    )
    if kind == "choice":
        result.update(choice_differences(original, actual, probabilities, context))
    else:
        result.update(score_differences(original, actual, context))
    return result


def index_cases(cases, label):
    indexed = {}
    for case in cases:
        name = case["name"]
        if name in indexed:
            raise ValueError(f"Duplicate {label} case: {name}")
        indexed[name] = case
    return indexed


def verify_reference(reference, request_bytes):
    if reference.get("status") != "completed-pinned-original-layer-stream":
        raise ValueError("Reference is not a completed original layer-stream run")
    for key, expected in (
        ("checkpointRevision", MODEL_REVISION),
        ("baseRevision", BASE_REVISION),
        ("upstreamRevision", UPSTREAM_REVISION),
        ("requestsSha256", hashlib.sha256(request_bytes).hexdigest()),
    ):
        if reference.get(key) != expected:
            raise ValueError(f"Reference {key} does not match its pin")
    assets = reference.get("checkpointSha256", {})
    for name, expected in {"base/model.safetensors": BASE_SHA256, **PINS}.items():
        if assets.get(name) != expected:
            raise ValueError(f"Reference asset hash differs: {name}")


def compare_row(row, fixtures, actual, seen):
    case_name, name = row["case"], row["name"]
    key = (case_name, name)
    if key in seen:
        raise ValueError(f"Duplicate reference row: {key}")
    seen.add(key)
    if case_name not in fixtures or case_name not in actual:
        raise ValueError(f"Missing fixture or browser case: {case_name}")
    fixture = fixtures[case_name]["request"]
    if row["requestSha256"] != request_digest(fixture):
        raise ValueError(f"Reference request differs: {case_name}")
    response = actual[case_name]["response"]
    if response.get("model") != MODEL_ID:
        raise ValueError(f"Unexpected browser model in {case_name}")
    return {
        "case": case_name,
        "question": name,
        **differences(row["answer"], response["answers"][name], f"{case_name}/{name}"),
    }


def select_case_questions(fixture, case, name):
    all_names = list(fixture["questions"])
    names = case.get("selection", all_names)
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError(f"Invalid question selection in {name}")
    if [question for question in all_names if question in names] != names:
        raise ValueError(f"Question selection differs from original ordering in {name}")
    if "selection" in case:
        request = {
            **fixture,
            "questions": {key: fixture["questions"][key] for key in names},
        }
        if (
            case.get("request") != request
            or list(case["request"]["questions"]) != names
        ):
            raise ValueError(
                f"Segment request differs from selected original questions in {name}"
            )
    return names


def selected_questions(fixtures, actual):
    return {
        name: select_case_questions(fixtures[name]["request"], case, name)
        for name, case in actual.items()
    }


def verify_coverage(actual, selected, seen):
    expected = {
        (name, question) for name, names in selected.items() for question in names
    }
    observed = {
        (name, question)
        for name, case in actual.items()
        for question in case["response"]["answers"]
    }
    if not seen or seen != expected or observed != expected:
        raise ValueError("Reference, fixture, and browser question coverage differ")


def summarize(actual, results):
    deltas = [
        delta for row in results for delta in row["probabilityDifferences"].values()
    ]
    question_maxima = [max(row["probabilityDifferences"].values()) for row in results]
    return {
        "status": "measured-not-release-approved",
        "releaseApproved": False,
        "cases": len(actual),
        "questions": len(results),
        "choiceChanges": sum(row.get("choiceChanged", False) for row in results),
        "maxProbabilityDifference": max(deltas),
        "meanProbabilityDifference": sum(deltas) / len(deltas),
        "medianProbabilityDifference": statistics.median(deltas),
        "p95ProbabilityDifference": sorted(deltas)[math.ceil(len(deltas) * 0.95) - 1],
        "meanQuestionMaxProbabilityDifference": sum(question_maxima)
        / len(question_maxima),
        "maxScoreDifference": max(row.get("scoreDifference", 0) for row in results),
        "maxConfidenceDifference": max(
            row.get("confidenceDifference", 0) for row in results
        ),
        "rows": results,
    }


def measure(request_bytes, references, capture):
    fixtures = index_cases(json.loads(request_bytes), "fixture")
    actual = index_cases(capture["cases"], "browser")
    selected = selected_questions(fixtures, actual)
    results, seen = [], set()
    for reference in references:
        verify_reference(reference, request_bytes)
        for row in reference["rows"]:
            if row["case"] not in selected or row["name"] not in selected[row["case"]]:
                continue
            results.append(compare_row(row, fixtures, actual, seen))
    verify_coverage(actual, selected, seen)
    report = summarize(actual, results)
    report["selection"] = selected
    report["scope"] = (
        "Selected per-question answers only; segmented calls are not full-request execution."
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("browser_capture", type=Path)
    parser.add_argument("references", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            measure(
                args.requests.read_bytes(),
                [json.loads(path.read_bytes()) for path in args.references],
                json.loads(args.browser_capture.read_bytes()),
            ),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

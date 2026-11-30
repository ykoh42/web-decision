"""Capture the pinned original engine's 33-question batching and usage, without model inference."""

import argparse
import hashlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from e4b_full_reference import (
    MODEL_REVISION,
    PINS,
    UPSTREAM_REVISION,
    sha256,
    verify_source,
)

REQUEST_SHA256 = "e7a7dc30477fba2057eb71ccb5698e503c086e81df05ebbbe7aa1ebbc442f8e5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verify_source(args.upstream)
    tokenizer_path = args.checkpoint / "tokenizer.json"
    if sha256(tokenizer_path) != PINS["tokenizer.json"]:
        raise ValueError("Incorrect pinned tokenizer")
    raw = args.requests.read_bytes()
    cases = json.loads(raw)
    request = next(case["request"] for case in cases if case["name"] == "batch-33")
    request_bytes = json.dumps(
        request, ensure_ascii=False, separators=(",", ":")
    ).encode()
    if hashlib.sha256(request_bytes).hexdigest() != REQUEST_SHA256:
        raise ValueError("The 33-question request differs from its pin")
    sys.path.insert(0, str(args.upstream / "src"))
    import torch
    from strands_decider.infer import EngineConfig, SystemOneEngine
    from strands_decider.schema import SystemOneRequest
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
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
    calls = []

    def score(state, questions, slots, shared):
        calls.append(
            {
                "stateTokens": len(state),
                "questions": len(questions),
                "sharedPrefix": shared,
            }
        )
        probabilities = torch.zeros((len(questions), max(slots)), dtype=torch.float32)
        for index, size in enumerate(slots):
            probabilities[index, :size] = 1 / size
        token_count = len(state) * (1 if shared else len(questions)) + sum(
            map(len, questions)
        )
        return probabilities, token_count

    def shared(state, questions, slots, kinds, offsets, *, rendered):
        return score(state, questions, slots, True)

    def separate(state, questions, slots, kinds, offsets, *, rendered):
        return score(state, questions, slots, False)

    engine._slot_probs_shared_prefix = shared
    engine._slot_probs_batched = separate
    response = engine.evaluate(SystemOneRequest.model_validate(request)).model_dump()
    if [(call["questions"], call["sharedPrefix"]) for call in calls] != [
        (32, True),
        (1, False),
    ]:
        raise ValueError("Unexpected upstream batch dispatch")
    if response["usage"] != {"input_tokens": 2330, "output_tokens": 33}:
        raise ValueError("Unexpected upstream token usage")
    evidence = {
        "status": "completed-original-protocol-only",
        "scope": "Original SystemOneEngine request batching with stubbed uniform scores; no model or GPU inference.",
        "upstreamRevision": UPSTREAM_REVISION,
        "checkpointRevision": MODEL_REVISION,
        "tokenizerSha256": PINS["tokenizer.json"],
        "requestsSha256": hashlib.sha256(raw).hexdigest(),
        "requestSha256": REQUEST_SHA256,
        "calls": calls,
        "usage": response["usage"],
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(evidence, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()

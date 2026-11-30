"""Pin the source and runtime used by the experimental original-model probes."""

import os
import subprocess
from pathlib import Path

import peft
import strands_decider
import torch
import transformers

UPSTREAM = "c3c845782095b31d438963ac2afcdfe41b49f757"


def reference_provenance():
    root = Path(strands_decider.__file__).resolve().parents[2]
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, env=environment
        ).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain"):
        raise ValueError("The original Strands source is not the pinned clean checkout")
    return {
        "source_commit": UPSTREAM,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }

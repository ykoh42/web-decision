"""Generate verified E4B layer bindings against one exact combined graph.

This can process selected layers or all 42; it does not pin or publish assets.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def representative(layer):
    full = layer % 6 == 5
    return (5 if full else 0) if layer < 24 else (29 if full else 24)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("graph_sha256")
    parser.add_argument("graph_report", type=Path)
    parser.add_argument("graph_report_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(42)))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite layer binding evidence")
    if (
        not args.layers
        or len(set(args.layers)) != len(args.layers)
        or any(layer < 0 or layer >= 42 for layer in args.layers)
    ):
        raise ValueError("Invalid or duplicated E4B layer index")
    report_bytes = args.graph_report.read_bytes()
    if (
        file_hash(args.graph) != args.graph_sha256
        or hashlib.sha256(report_bytes).hexdigest() != args.graph_report_sha256
    ):
        raise ValueError("Combined graph or report SHA-256 differs from its input pin")
    graph_report = json.loads(report_bytes)
    if graph_report["wasm"]["wasm_sha256"] != args.graph_sha256:
        raise ValueError("Combined graph report points to another WASM")
    args.output.mkdir()
    records = []
    builder = Path(__file__).with_name("build_layer_bindings.py")
    for layer in args.layers:
        output = args.output / f"layer-{layer:02}.json"
        subprocess.run(
            [
                sys.executable,
                str(builder),
                str(args.base),
                str(args.checkpoint),
                str(layer),
                str(output),
            ],
            check=True,
        )
        data = json.loads(output.read_bytes())
        family = representative(layer)
        if data["layer"] != layer or any(
            data[f"{stage}_ir_sha256"]
            != graph_report["stage_ir_sha256"][f"{stage}{family}"]
            for stage in ("project", "tail")
        ):
            raise ValueError(f"Layer {layer} graph does not match family {family}")
        records.append(
            {
                "layer": layer,
                "family": family,
                "file": output.name,
                "sha256": file_hash(output),
            }
        )
        print(json.dumps({"checked": layer, "count": len(records)}), flush=True)
    if (
        file_hash(args.graph) != args.graph_sha256
        or file_hash(args.graph_report) != args.graph_report_sha256
    ):
        raise ValueError("Combined graph evidence changed during generation")
    result = {
        "status": "complete",
        "graph_sha256": args.graph_sha256,
        "graph_report_sha256": args.graph_report_sha256,
        "base_full_sha_verified_this_run": False,
        "layers": records,
        "scope": "selected layers only; base inventory, GPU and release verification remain required",
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

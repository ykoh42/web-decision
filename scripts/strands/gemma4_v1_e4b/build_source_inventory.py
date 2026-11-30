"""Build a pinned range inventory for the original E4B v1 source files.

This preparation tool reads and hashes the entire selected input before writing
anything. It is not a browser loader and does not publish or register a model.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import struct
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gemma4_v2_inventory",
    Path(__file__).resolve().parent.parent / "gemma4_v2" / "build_source_inventory.py",
)
if spec is None or spec.loader is None:
    raise ImportError("Gemma v2 range inventory helpers are unavailable")
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
CHUNK = helpers.CHUNK
hash_segments = helpers.hash_segments
make_segments = helpers.make_segments

SOURCES = {
    "base": {
        "repository": "google/gemma-4-E4B-it",
        "revision": "ee0ef6023621cff504d758262d4e04895a5af4a2",
        "file": "model.safetensors",
        "bytes": 15992595884,
        "sha256": "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
        "dtype": "BF16",
    },
    "adapter": {
        "repository": "StrandsAgents/strands-decider-E4B-gemma4-v1-2610",
        "revision": "1344d44397c457f3be34b8ff15c593b41248c6bf",
        "file": "lora/adapter_model.safetensors",
        "bytes": 418644768,
        "sha256": "0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944",
        "dtype": "F32",
    },
    "head": {
        "repository": "StrandsAgents/strands-decider-E4B-gemma4-v1-2610",
        "revision": "1344d44397c457f3be34b8ff15c593b41248c6bf",
        "file": "head.safetensors",
        "bytes": 15755752,
        "sha256": "609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113",
        "dtype": "F32",
    },
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate safetensors header key: {key}")
        result[key] = value
    return result


def parse_tensors(header, origin, dtype):
    tensors = {}
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        if descriptor["dtype"] != dtype:
            raise ValueError("Unexpected safetensors dtype")
        shape, bounds = descriptor["shape"], descriptor["data_offsets"]
        if (
            any(type(value) is not int or value < 0 for value in shape + bounds)
            or len(bounds) != 2
        ):
            raise ValueError("Invalid tensor shape or bounds")
        start, end = bounds
        element_bytes = {"BF16": 2, "F32": 4}[dtype]
        if end < start or end - start != math.prod(shape) * element_bytes:
            raise ValueError("Tensor bounds do not match its shape")
        tensors[name] = {
            "offset": origin + start,
            "length": end - start,
            "shape": shape,
            "dtype": dtype,
        }
    return tensors


def validate_tensor_ranges(tensors, origin, total):
    ranges = sorted(
        (item["offset"], item["offset"] + item["length"]) for item in tensors.values()
    )
    position = origin
    for start, end in ranges:
        if start != position or end > total:
            raise ValueError("Overlapping, missing, or out-of-file tensor bytes")
        position = end
    if position != total:
        raise ValueError("Unaccounted trailing tensor bytes")


def read_tensors(stream, total, dtype):
    raw = stream.read(8)
    if len(raw) != 8:
        raise ValueError("Truncated safetensors header")
    size = struct.unpack("<Q", raw)[0]
    if not 0 < size <= 16 * 1024 * 1024 or size > total - 8:
        raise ValueError("Invalid safetensors header size")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated safetensors header")
    header = json.loads(data, object_pairs_hook=unique_object)
    origin = 8 + size
    tensors = parse_tensors(header, origin, dtype)
    validate_tensor_ranges(tensors, origin, total)
    return origin, tensors


def build(path, kind):
    info = SOURCES[kind]
    total = path.stat().st_size
    if total != info["bytes"]:
        raise ValueError("Source length differs from pinned upstream asset")
    with path.open("rb") as stream:
        if total > 1024**3 and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(stream.fileno(), fcntl.F_NOCACHE, 1)
        header_bytes, tensors = read_tensors(stream, total, info["dtype"])
        segments = (
            make_segments(tensors, total) if kind == "base" else [(0, total, CHUNK)]
        )
        digest, chunks = hash_segments(stream, segments)
    if digest != info["sha256"]:
        raise ValueError("Source SHA-256 differs from pinned upstream asset")
    return {
        "format": "web-decision-strands-gemma4-v1-e4b-source-v1",
        **info,
        "headerBytes": header_bytes,
        "chunks": chunks,
        "tensors": tensors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=SOURCES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite inventory")
    result = build(args.source, args.kind)
    payload = json.dumps(result, separators=(",", ":")).encode() + b"\n"
    with args.output.open("xb") as output:
        output.write(payload)
    print(
        json.dumps(
            {
                "status": "complete",
                "kind": args.kind,
                "chunks": len(result["chunks"]),
                "inventory_sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()

"""Hash the pinned original checkpoint in ranges suitable for browser loading."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MODEL_SHA256 = "593a28a67754653c7ffffff80a5186f18966cc6262c2f4f097414c187e5fd48c"
REPOSITORY = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
REVISION = "a5f32ea1bffe2e91c25c0c641d444e8115e28212"
CHUNK = 4 * 1024 * 1024
EMBEDDINGS = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens_per_layer.weight",
)


def read_exact(file, count):
    result = bytearray()
    while len(result) < count:
        piece = file.read(count - len(result))
        if not piece:
            raise ValueError("Truncated checkpoint")
        result.extend(piece)
    return result


def read_header_bytes(file):
    prefix = read_exact(file, 8)
    header_size = struct.unpack("<Q", prefix)[0]
    if header_size > 16 * 1024 * 1024:
        raise ValueError("Unexpected safetensors header size")
    encoded = read_exact(file, header_size)
    header = json.loads(encoded)
    base = 8 + header_size
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise ValueError("Unexpected tensor dtype")
        start, end = info["data_offsets"]
        tensors[name] = {
            "offset": base + start,
            "length": end - start,
            "shape": info["shape"],
            "dtype": info["dtype"],
        }
    return prefix + encoded, tensors


def read_header(file):
    raw, tensors = read_header_bytes(file)
    return len(raw), tensors


def make_segments(tensors, total):
    tables = []
    for name in EMBEDDINGS:
        tensor = tensors[name]
        shape = tensor["shape"]
        if len(shape) != 2 or tensor["length"] != math.prod(shape) * 2:
            raise ValueError("Unexpected embedding shape")
        tables.append(
            (tensor["offset"], tensor["offset"] + tensor["length"], shape[1] * 2 * 64)
        )
    tables.sort()
    segments = []
    cursor = 0
    for start, end, block in tables:
        if not cursor <= start < end <= total or block > CHUNK:
            raise ValueError("Unexpected embedding offsets")
        segments.extend(((cursor, start, CHUNK), (start, end, block)))
        cursor = end
    segments.append((cursor, total, CHUNK))
    return segments


def finish_chunk(file, size, complete, first):
    """Hash one logical range, accumulating short reads into the same range."""
    chunk = hashlib.sha256()
    chunk.update(first)
    complete.update(first)
    remaining = size - len(first)
    while remaining:
        piece = file.read(remaining)
        if not piece:
            raise ValueError("Truncated checkpoint")
        chunk.update(piece)
        complete.update(piece)
        remaining -= len(piece)
    return chunk.hexdigest()


def hash_stream_segments(file, segments, header):
    """Hash the already-read header and continue through EOF without seeking."""
    prefix = memoryview(header)
    complete = hashlib.sha256()
    chunks = []
    cursor = 0
    for start, end, block in segments:
        if cursor != start:
            raise ValueError("Unexpected file position")
        while cursor < end:
            size = min(block, end - cursor)
            digest = finish_chunk(file, size, complete, prefix[cursor : cursor + size])
            chunks.append([cursor, size, digest])
            cursor += size
            if len(chunks) % 2048 == 0:
                print("hashed MiB:", cursor // (1024 * 1024), flush=True)
    if cursor < len(prefix) or file.read(1):
        raise ValueError("Checkpoint contains bytes after the expected end")
    return complete.hexdigest(), chunks


def hash_segments(file, segments):
    file.seek(0)
    return hash_stream_segments(file, segments, b"")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = args.checkpoint / "model.safetensors"
    total = model.stat().st_size
    with model.open("rb") as file:
        base, tensors = read_header(file)
        digest, chunks = hash_segments(file, make_segments(tensors, total))
    if digest != MODEL_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from pinned source")
    result = {
        "format": "web-decision-strands-gemma4-v2-source-v1",
        "repository": REPOSITORY,
        "revision": REVISION,
        "file": "model.safetensors",
        "bytes": total,
        "sha256": MODEL_SHA256,
        "headerBytes": base,
        "chunks": chunks,
        "tensors": tensors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(
        "Verified checkpoint and wrote",
        len(chunks),
        "range hashes for",
        len(tensors),
        "tensors",
        flush=True,
    )


if __name__ == "__main__":
    main()

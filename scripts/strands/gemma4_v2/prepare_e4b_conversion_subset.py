"""Project verified checkpoint ranges into a smaller, conversion-only safetensors."""

import argparse
import hashlib
import json
import os
import re
import struct
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from prepare_e4b_source import FILE_PINS, REPOSITORY, REVISION, verify_small_inputs

GIB = 1024**3
MAX_TRANSFER = 4 * GIB
MIN_FREE = 14 * GIB
MAX_RANGE = 8 * 1024 * 1024
CHECKPOINT = "model.safetensors"
MANIFEST = "conversion-subset.json"
FAMILIES = (0, 5, 24, 29)
CONVERSION_TENSORS = (
    "model.language_model.norm.weight",
    "model.language_model.per_layer_model_projection.weight",
    "model.language_model.per_layer_projection_norm.weight",
)
VISION = ("model.vision_tower.", "model.embed_vision.")
SOURCE_FORMAT = "web-decision-strands-gemma4-v2-source-v1"
SUBSET_FORMAT = "web-decision-gemma4-e4b-v2-conversion-subset-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def metadata(path):
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        size = stream.tell()
    return {"bytes": size, "sha256": sha}


def is_digest(text):
    return isinstance(text, str) and re.fullmatch(r"[0-9a-f]{64}", text) is not None


def read_inventory(path, expected_hash):
    raw = path.read_bytes()
    if digest(raw) != expected_hash:
        raise ValueError("E4B conversion requires the exact verified inventory digest")
    inventory = json.loads(raw)
    expected_size, expected_sha = FILE_PINS[CHECKPOINT]
    identity = (
        inventory.get("format"),
        inventory.get("repository"),
        inventory.get("revision"),
        inventory.get("file"),
        inventory.get("bytes"),
        inventory.get("sha256"),
    )
    if identity != (
        SOURCE_FORMAT,
        REPOSITORY,
        REVISION,
        CHECKPOINT,
        expected_size,
        expected_sha,
    ):
        raise ValueError(
            "The inventory does not identify the complete pinned E4B checkpoint"
        )
    return inventory


def conversion_tensors(inventory):
    families = tuple(f"model.language_model.layers.{layer}." for layer in FAMILIES)
    prefixes = (*VISION, *families)
    tensors = inventory["tensors"]
    selected = [
        (name, tensor)
        for name, tensor in tensors.items()
        if name in CONVERSION_TENSORS or name.startswith(prefixes)
    ]
    names = {name for name, _ in selected}
    if not set(CONVERSION_TENSORS) <= names or any(
        not any(name.startswith(prefix) for name in names) for prefix in prefixes
    ):
        raise ValueError("The inventory lacks required E4B conversion tensors")
    return sorted(selected, key=lambda row: row[1]["offset"])


def projected_header(selected, inventory):
    output = {}
    written = 0
    last = inventory["headerBytes"]
    for name, tensor in selected:
        start, size = tensor["offset"], tensor["length"]
        if (
            tensor["dtype"] != "BF16"
            or not last <= start < start + size <= inventory["bytes"]
        ):
            raise ValueError(f"Invalid conversion tensor span: {name}")
        output[name] = dict(
            dtype="BF16", shape=tensor["shape"], data_offsets=[written, written + size]
        )
        written += size
        last = start + size
    raw = json.dumps(output, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, written


def intersect_tensors(selected, index, offset, end):
    segments = []
    while index < len(selected):
        _, tensor = selected[index]
        start = tensor["offset"]
        if start >= end:
            break
        limit = start + tensor["length"]
        segments.append((max(start, offset) - offset, min(end, limit) - offset))
        if limit > end:
            break
        index += 1
    return index, segments


def selected_ranges(inventory, selected):
    requested = []
    index = 0
    cursor = 0
    for offset, length, sha in inventory["chunks"]:
        if (
            offset != cursor
            or type(length) is not int
            or not 0 < length <= MAX_RANGE
            or not is_digest(sha)
        ):
            raise ValueError("Invalid original checkpoint ranges")
        end = cursor = offset + length
        index, segments = intersect_tensors(selected, index, offset, end)
        if segments:
            requested.append((offset, length, sha, segments))
    if cursor != inventory["bytes"] or index != len(selected):
        raise ValueError("Incomplete checkpoint range inventory")
    return requested


def plan(inventory):
    selected = conversion_tensors(inventory)
    header, payload = projected_header(selected, inventory)
    requests = selected_ranges(inventory, selected)
    summary = {
        "tensorCount": len(selected),
        "rangeCount": len(requests),
        "transferBytes": sum(length for _, length, _, _ in requests),
        "subsetBytes": len(header) + payload,
    }
    return header, requests, summary


def checked_range(raw, length, expected):
    if len(raw) != length or digest(raw) != expected:
        raise ValueError("E4B conversion range size or SHA-256 differs")
    return raw


def fetch_range(offset, length, total):
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{CHECKPOINT}?download=true"
    end = offset + length - 1
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        expected = f"bytes {offset}-{end}/{total}"
        if (
            response.status != 206
            or urlsplit(response.geturl()).scheme != "https"
            or response.headers.get("Content-Range") != expected
            or response.headers.get("Content-Encoding", "identity") != "identity"
        ):
            raise ValueError(f"Unexpected E4B HTTP range response at byte {offset}")
        return response.read(length + 1)


def write_subset(output, header, requests, total, fetch=fetch_range):
    output.write(header)
    for offset, length, sha, pieces in requests:
        raw = memoryview(checked_range(fetch(offset, length, total), length, sha))
        for start, end in pieces:
            output.write(raw[start:end])


def require_free(path, bytes_needed):
    stat = os.statvfs(path)
    if stat.f_bavail * stat.f_frsize < MIN_FREE + bytes_needed:
        raise ValueError("E4B conversion would leave less than 14 GiB free")


def stage_subset(
    inventory, inventory_sha, small_assets, destination, fetch=fetch_range
):
    header, requests, summary = plan(inventory)
    if max(summary["subsetBytes"], summary["transferBytes"]) > MAX_TRANSFER:
        raise ValueError("E4B conversion subset exceeds the 4 GiB bound")
    require_free(destination.parent, summary["subsetBytes"])
    assets = verify_small_inputs(small_assets)

    def guarded_fetch(offset, length, total):
        require_free(destination.parent, 0)
        return fetch(offset, length, total)

    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "conversion"
        staging.mkdir()
        projected = staging / CHECKPOINT
        with projected.open("wb") as output:
            write_subset(output, header, requests, inventory["bytes"], guarded_fetch)
        if projected.stat().st_size != summary["subsetBytes"]:
            raise ValueError("Projected E4B model is incomplete")
        require_free(destination.parent, 0)
        for name in assets:
            (staging / name).symlink_to((small_assets / name).resolve())
        report = {
            "format": SUBSET_FORMAT,
            "repository": REPOSITORY,
            "revision": REVISION,
            "verifiedSourceInventorySha256": inventory_sha,
            "fullCheckpointSha256": inventory["sha256"],
            "subset": metadata(projected),
            **summary,
        }
        (staging / MANIFEST).write_text(
            json.dumps(report, separators=(",", ":")) + "\n"
        )
        staging.rename(destination)
    return report


def open_verified_subset(checkpoint, inventory_path, inventory_sha, receipt_sha):
    inventory = read_inventory(inventory_path, inventory_sha)
    receipt = (checkpoint / MANIFEST).read_bytes()
    if digest(receipt) != receipt_sha:
        raise ValueError("E4B conversion subset receipt digest differs")
    report = json.loads(receipt)
    header, _, summary = plan(inventory)
    obligation = {
        "format": SUBSET_FORMAT,
        "repository": REPOSITORY,
        "revision": REVISION,
        "verifiedSourceInventorySha256": inventory_sha,
        "fullCheckpointSha256": inventory["sha256"],
        **summary,
    }
    if any(report.get(key) != value for key, value in obligation.items()):
        raise ValueError("E4B conversion subset receipt differs from the verified plan")
    if verify_small_inputs(checkpoint) != inventory["smallAssets"]:
        raise ValueError("E4B small assets differ from the verified source inventory")
    model = checkpoint / CHECKPOINT
    if (
        model.stat().st_size != summary["subsetBytes"]
        or metadata(model) != report["subset"]
    ):
        raise ValueError(
            "E4B conversion subset bytes differ from their verified receipt"
        )
    with model.open("rb") as stream:
        if stream.read(len(header)) != header:
            raise ValueError(
                "E4B conversion subset header differs from the verified order"
            )
    return inventory, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--small-assets", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        inventory = read_inventory(args.inventory, args.inventory_sha256)
        if args.output is None:
            print(json.dumps(plan(inventory)[2]))
            return
        if (
            args.small_assets is None
            or args.output.exists()
            or not args.output.parent.is_dir()
        ):
            raise ValueError("Supply verified small assets and a new output path")
        value = stage_subset(
            inventory, args.inventory_sha256, args.small_assets, args.output
        )
        print(json.dumps(value))
    except (OSError, ValueError) as error:
        parser.exit(1, f"E4B conversion source rejected: {error}\n")


if __name__ == "__main__":
    main()

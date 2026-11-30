"""Build independent E4B v1 WebGPU evidence with pinned, unmodified TVM.

The preflight checks versions and file sizes without loading model weights or using a GPU.
The actual build streams and verifies the full checkpoints; run it only when resources permit.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
MODEL = "strands-decider-e4b-gemma4-v1-2610"
REPOSITORY = "StrandsAgents/strands-decider-E4B-gemma4-v1-2610"
REVISION = "1344d44397c457f3be34b8ff15c593b41248c6bf"
TVM_REVISION = "7b5acb32bd271342a24130f4ef439ff6c2e52c6c"
EMSDK_REVISION = "d7b4130688bfa348392b921ab04015aa15c4f154"
WASM_SHA = "22d0508a753e3d55f1d5b307aa99bacd6f262a0d3adfd46785ddb900f6a14749"
WHEELS = {
    "apache-tvm": (
        "tvm",
        "d61102c6b039b889dd66a2cbd4058d0308e43b02a04d86981478674a0a5de2e9",
    ),
    "apache-tvm-ffi": (
        "tvm_ffi",
        "228f6243cf32820c53f54eaaeb3432ce4807e046495836efed5c4a741471c0a9",
    ),
}
RUNTIME_BC = {
    "wasm_runtime.bc": "1974cd7846e3735735fe48828856b7113257a426c24a49e44f45c79c412b972f",
    "tvmjs_support.bc": "24088d9f55002852d513af36b64770dacb1825e5dffebb95d23b43f104b19fc9",
    "webgpu_runtime.bc": "c4baf79ed300de425db4d81743ab89d36cee323e40e18904c4ef7f196f2fe0aa",
}
PACKAGES = {
    "apache-tvm": "0.27.0.post1",
    "apache-tvm-ffi": "0.1.15.post1",
    "numpy": "2.4.6",
    "peft": "0.21.0",
    "safetensors": "0.8.0",
    "torch": "2.8.0",
    "transformers": "5.22.2",
}
WEIGHTS = {
    "base": (
        "model.safetensors",
        15992595884,
        "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503",
    ),
    "adapter": (
        "lora/adapter_model.safetensors",
        418644768,
        "0fd1bf62d764747b6f8531dbe153e79655fb0c8cbfdf5c85abae2d658974b944",
    ),
    "head": (
        "head.safetensors",
        15755752,
        "609cd2b6fdd4c65b6b5df1abfcb0c7a60dced2d50322e7610f64f5c92fbba113",
    ),
}


def git(root, *args):
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull})
    return subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "-c",
            "core.fsmonitor=false",
            "-C",
            str(root),
            *args,
        ],
        text=True,
        env=env,
    ).strip()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_files(base, checkpoint, full_hash):
    paths = {
        "base": base / WEIGHTS["base"][0],
        "adapter": checkpoint / WEIGHTS["adapter"][0],
        "head": checkpoint / WEIGHTS["head"][0],
    }
    for role, path in paths.items():
        _, size, digest = WEIGHTS[role]
        if (
            not path.is_file()
            or path.stat().st_size != size
            or (full_hash and sha(path) != digest)
        ):
            raise ValueError(f"Pinned {role} checkpoint differs.")
    return paths


def verify_wheel_member(archive, item, root, package):
    path = PurePosixPath(item.filename)
    if ".." in path.parts or path.is_absolute():
        raise ValueError("Unexpected wheel member path.")
    target = root.joinpath(*path.parts)
    if (
        not target.is_file()
        or target.is_symlink()
        or not target.resolve().is_relative_to(root)
    ):
        raise ValueError(f"Missing installed {package} file: {item.filename}")
    with archive.open(item) as stream:
        expected_file = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha(target) != expected_file:
        raise ValueError(f"Installed {package} differs from its wheel: {item.filename}")
    return target.resolve()


def verify_wheel(package, wheel):
    prefix, expected = WHEELS[package]
    if sha(wheel) != expected:
        raise ValueError(f"The {package} wheel differs from its pinned official bytes.")
    root = Path(importlib.metadata.distribution(package).locate_file("")).resolve()
    installed = set()
    with ZipFile(wheel) as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if item.is_dir() or not path.parts or path.parts[0] != prefix:
                continue
            installed.add(verify_wheel_member(archive, item, root, package))
    extras = (root / prefix).rglob("*")
    if any(
        path.is_file()
        and path.suffix in {".py", ".pyi", ".so", ".dylib"}
        and path.resolve() not in installed
        for path in extras
    ):
        raise ValueError(f"Unexpected installed {package} executable file.")
    return {"wheelSha256": expected, "verifiedFiles": len(installed)}


def environment(base, checkpoint, tvm_source, emsdk, tvm_wheel, ffi_wheel):
    if git(ROOT, "status", "--porcelain"):
        raise ValueError("Model source checkout must be clean.")
    if git(tvm_source, "rev-parse", "HEAD") != TVM_REVISION or git(
        tvm_source, "status", "--porcelain"
    ):
        raise ValueError("Pinned TVM source must be unchanged.")
    if git(emsdk, "rev-parse", "HEAD") != EMSDK_REVISION:
        raise ValueError("Emscripten checkout differs from the pin.")
    for name, expected in RUNTIME_BC.items():
        if sha(tvm_source / "web/dist/wasm" / name) != expected:
            raise ValueError(f"Pinned TVM runtime input differs: {name}")
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    if versions != PACKAGES:
        raise ValueError("Python build packages differ from their pins.")
    wheels = {
        "apache-tvm": verify_wheel("apache-tvm", tvm_wheel),
        "apache-tvm-ffi": verify_wheel("apache-tvm-ffi", ffi_wheel),
    }
    checkpoint_files(base, checkpoint, False)
    return {
        "sourceCommit": git(ROOT, "rev-parse", "HEAD"),
        "packages": versions,
        "tvmRevision": TVM_REVISION,
        "emsdkRevision": EMSDK_REVISION,
        "wheels": wheels,
        "checkpointHashesVerified": False,
    }


def build(args):
    before = environment(
        args.base,
        args.checkpoint,
        args.tvm_source,
        args.emsdk,
        args.tvm_wheel,
        args.ffi_wheel,
    )
    checkpoint_files(args.base, args.checkpoint, True)
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Build evidence must be outside the source checkout.")
    output.mkdir()
    command = [
        sys.executable,
        str(ROOT / "scripts/strands/gemma4_v1_e4b/build_combined_graph.py"),
        str(args.base),
        str(args.checkpoint),
        str(output / "build"),
        "--wasm",
        "--stable-shapes",
        "--tvm-source",
        str(args.tvm_source),
        "--emsdk",
        str(args.emsdk),
    ]
    env = {
        **os.environ,
        "PYTHONHASHSEED": str(args.seed),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPYCACHEPREFIX": str(output / "python-cache"),
    }
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "TVM_LIBRARY_PATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "DYLD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
    ):
        env.pop(name, None)
    with (output / "build.log").open("xb") as log:
        subprocess.run(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    after = environment(
        args.base,
        args.checkpoint,
        args.tvm_source,
        args.emsdk,
        args.tvm_wheel,
        args.ffi_wheel,
    )
    if before != after:
        raise ValueError("Build environment changed during compilation.")
    checkpoint_files(args.base, args.checkpoint, True)
    original = json.loads((output / "build/report.json").read_text())
    wasm = output / "build/graph.wasm"
    if (
        original.get("status") != "complete"
        or original.get("functions") != 131
        or original["wasm"].get("stable_shape_helpers") is not True
        or original["wasm"].get("tvm_revision") != TVM_REVISION
        or original["wasm"].get("emsdk_revision") != EMSDK_REVISION
        or original["wasm"].get("runtime_file_sha256") != RUNTIME_BC
        or original["wasm"].get("wasm_sha256") != WASM_SHA
        or sha(wasm) != WASM_SHA
    ):
        raise ValueError("Rebuilt graph differs from the pinned native TVM artifact.")
    report = {
        "evidenceSchema": "web-decision-tvm-build-v1",
        "modelId": MODEL,
        "artifact": "graph.wasm",
        "status": "success",
        "target": "webgpu / wasm32",
        "wasm": "build/graph.wasm",
        "wasmSha256": WASM_SHA,
        "wasmBytes": wasm.stat().st_size,
        "embeddedBuildRoot": False,
        "tvmVersion": PACKAGES["apache-tvm"],
        "buildBackend": "native-tvm",
        "repository": REPOSITORY,
        "modelRevision": REVISION,
        "onnxImportOrExportUsed": False,
        "tvmWheelSha256": WHEELS["apache-tvm"][1],
        "ffiWheelSha256": WHEELS["apache-tvm-ffi"][1],
        "baseCheckpointSha256": WEIGHTS["base"][2],
        "adapterCheckpointSha256": WEIGHTS["adapter"][2],
        "headCheckpointSha256": WEIGHTS["head"][2],
        "wasmRuntimeSha256": RUNTIME_BC["wasm_runtime.bc"],
        "tvmjsSupportSha256": RUNTIME_BC["tvmjs_support.bc"],
        "webgpuRuntimeSha256": RUNTIME_BC["webgpu_runtime.bc"],
        "buildEnvironment": {
            "nativeTvm": {
                "source": {"revision": TVM_REVISION, "patches": []},
                "pythonPackage": {"version": PACKAGES["apache-tvm"]},
            },
            "packages": PACKAGES,
            "emsdkRevision": EMSDK_REVISION,
            "verifiedWheels": before["wheels"],
            "runtimeBitcodeSha256": RUNTIME_BC,
        },
        "sourceCommit": before["sourceCommit"],
        "checkpointSha256": {k: v[2] for k, v in WEIGHTS.items()},
        "upstreamBuildReportSha256": sha(output / "build/report.json"),
        "buildLogSha256": sha(output / "build.log"),
        "command": command,
        "scope": "independent native graph rebuild; no GPU or release approval",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    record = {
        "schemaVersion": 1,
        "builds": [
            {
                "modelId": MODEL,
                "artifact": "graph.wasm",
                "buildRoot": str(output),
                "wasm": "build/graph.wasm",
                "report": "report.json",
            }
        ],
    }
    (output / "evidence.json").write_text(json.dumps(record, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "base",
        "checkpoint",
        "tvm-source",
        "emsdk",
        "tvm-wheel",
        "ffi-wheel",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed <= 4294967295:
        parser.error("seed must fit an unsigned 32-bit integer")
    result = (
        environment(
            args.base,
            args.checkpoint,
            args.tvm_source,
            args.emsdk,
            args.tvm_wheel,
            args.ffi_wheel,
        )
        if args.preflight
        else build(args)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

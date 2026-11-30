"""Small CPU checks for deterministic Gemma shape-helper lowering."""

import hashlib
import os
import subprocess
import sys
import unittest

import numpy as np
import tvm
import tvm_ffi
from canonical_shape_stores import canonical_stores
from stable_shape_helpers import stable_helpers
from tvm import relax
from tvm.script import tirx as T


@T.prim_func
def independent_slots(slots: T.Buffer((4,), "int64")):
    T.func_attr({"tirx.is_host_func": True, "global_symbol": "shape_func"})
    slots[2] = slots[0] * 4
    slots[1] = slots[0] * 2


@T.prim_func
def dependent_slots(slots: T.Buffer((4,), "int64")):
    T.func_attr({"tirx.is_host_func": True, "global_symbol": "shape_func"})
    slots[2] = slots[0] * 4
    slots[1] = slots[2] * 2


def two_matmuls():
    n = tvm.tirx.Var("n", "int64")
    x = relax.Var("x", relax.TensorType((n, 8), "float32"))
    weights = [
        relax.Var(f"w{i}", relax.TensorType((8, width), "float32"))
        for i, width in enumerate((13, 17))
    ]
    builder = relax.BlockBuilder()
    with builder.function("main", [x, *weights]):
        with builder.dataflow():
            result = builder.emit_output(
                relax.Tuple(
                    [builder.emit(relax.op.matmul(x, weight)) for weight in weights]
                )
            )
        builder.emit_func_output(result)
    return builder.get()


def build_and_check():
    default = relax.get_pipeline("default")
    result = []

    @tvm.transform.module_pass(opt_level=0)
    def pipeline(module, _context):
        module = stable_helpers(default(module))
        result.append(hashlib.sha256(module.script().encode()).hexdigest())
        return module

    executable = relax.build(two_matmuls(), target="llvm", relax_pipeline=pipeline)
    vm = relax.VirtualMachine(executable, tvm.cpu())
    for length in (1, 2, 31, 255):
        x = np.arange(length * 8, dtype=np.float32).reshape(length, 8)
        weights = [np.ones((8, width), np.float32) for width in (13, 17)]
        actual = vm["main"](
            tvm.runtime.tensor(x), *(tvm.runtime.tensor(w) for w in weights)
        )
        for got, weight in zip(actual, weights, strict=True):
            np.testing.assert_array_equal(got.numpy(), x @ weight)
    print(result[0])


class StableShapeTests(unittest.TestCase):
    def test_only_independent_stores_are_reordered(self):
        for func, should_change in (
            (independent_slots, True),
            (dependent_slots, False),
        ):
            original = tvm.IRModule({"shape_func": func})
            actual = canonical_stores(original)["shape_func"]
            self.assertEqual(not tvm_ffi.structural_equal(func, actual), should_change)

    def test_non_host_functions_are_not_reordered(self):
        func = independent_slots.with_attr("tirx.is_host_func", False)
        actual = canonical_stores(tvm.IRModule({"shape_func": func}))["shape_func"]
        self.assertTrue(tvm_ffi.structural_equal(func, actual))

    def test_does_not_reorder_unrelated_host_function(self):
        func = independent_slots.with_attr("global_symbol", "some_other_function")
        actual = canonical_stores(tvm.IRModule({"other": func}))["other"]
        self.assertTrue(tvm_ffi.structural_equal(func, actual))

    def test_rejects_unexpected_exported_shape_helper_name(self):
        func = independent_slots.with_attr("global_symbol", "unexpected")
        with self.assertRaisesRegex(ValueError, "Unexpected exported helper name"):
            stable_helpers(tvm.IRModule({"shape_func": func}))

    def test_independent_processes_produce_same_ir_and_correct_results(self):
        hashes = []
        for _ in range(3):
            result = subprocess.run(
                [sys.executable, __file__, "--worker"],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONHASHSEED": "0"},
            )
            hashes.append(result.stdout.strip().splitlines()[-1])
        self.assertEqual(len(set(hashes)), 1, hashes)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        build_and_check()
    else:
        unittest.main()

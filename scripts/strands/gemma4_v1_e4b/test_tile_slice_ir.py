"""Check every tiled E4B input row and output without running a GPU."""

import unittest

import numpy as np
import tvm
from tile_slice_ir import build_concat, build_kv_concat, build_query, build_rows
from tvm import relax


class TileSliceTest(unittest.TestCase):
    def test_query_and_input_tiles_cover_every_row(self):
        length = 129
        for kind, width in (
            ("query", 256),
            ("query", 512),
            ("rows", 256),
            ("rows", 2560),
        ):
            with self.subTest(kind=kind, width=width):
                graph = build_query(width) if kind == "query" else build_rows(width)
                vm = relax.VirtualMachine(relax.build(graph, target="llvm"), tvm.cpu())
                shape = (1, 8, length, width) if kind == "query" else (1, length, width)
                original = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                axis = 2 if kind == "query" else 1
                parts = []
                for start, count in ((0, 64), (64, 64), (128, 1)):
                    output = vm["main"](
                        tvm.runtime.tensor(original),
                        tvm.runtime.tensor(np.array([start], np.int32)),
                        tvm.runtime.tensor(np.zeros((1, count), np.float32)),
                    ).numpy()
                    parts.append(output)
                np.testing.assert_array_equal(
                    np.concatenate(parts, axis=axis), original
                )

    def test_concat_preserves_full_order(self):
        vm = relax.VirtualMachine(relax.build(build_concat(), target="llvm"), tvm.cpu())
        first = np.arange(2 * 2560, dtype=np.float32).reshape(1, 2, 2560)
        second = -np.arange(3 * 2560, dtype=np.float32).reshape(1, 3, 2560)
        output = vm["main"](
            tvm.runtime.tensor(first), tvm.runtime.tensor(second)
        ).numpy()
        np.testing.assert_array_equal(output, np.concatenate((first, second), axis=1))

    def test_prefix_kv_concat_preserves_heads_positions_and_channels(self):
        for width in (256, 512):
            with self.subTest(width=width):
                vm = relax.VirtualMachine(
                    relax.build(build_kv_concat(width), target="llvm"), tvm.cpu()
                )
                for prefix, suffix in ((1, 1), (2, 3), (64, 1), (1, 64)):
                    first = np.arange(2 * prefix * width, dtype=np.float32).reshape(
                        1, 2, prefix, width
                    )
                    second = -np.arange(2 * suffix * width, dtype=np.float32).reshape(
                        1, 2, suffix, width
                    )
                    output = vm["main"](
                        tvm.runtime.tensor(first), tvm.runtime.tensor(second)
                    ).numpy()
                    np.testing.assert_array_equal(
                        output, np.concatenate((first, second), axis=2)
                    )

    def test_generates_webgpu_shaders_without_gpu_execution(self):
        target = tvm.target.Target("webgpu", host="llvm")
        for graph in (
            build_query(256),
            build_query(512),
            build_rows(256),
            build_rows(2560),
            build_concat(),
            build_kv_concat(256),
            build_kv_concat(512),
        ):
            executable = relax.build(graph, target=target)
            shaders = [
                shader.inspect_source()
                for host in executable.mod.imports
                for shader in host.imports
                if shader.kind == "webgpu"
            ]
            self.assertTrue(shaders)
            self.assertTrue(all(shaders))


if __name__ == "__main__":
    unittest.main()

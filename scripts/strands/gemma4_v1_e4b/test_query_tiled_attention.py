"""Compare tiled E4B attention to the upstream BF16 attention implementation."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import tvm
from causal_attention import KV_HEADS, QUERY_HEADS
from query_tiled_attention import QUERY_TILE, lower_attention_tile, query_tiles
from transformers.masking_utils import (
    causal_mask_function,
    sliding_window_causal_mask_function,
)
from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
from tvm import relax


def bf16_order(value):
    bits = (value.view(np.uint32) >> 16).astype(np.int32)
    return np.where(bits & 0x8000, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)


class QueryTileTests(unittest.TestCase):
    def test_tiles_cover_all_rows(self):
        for length in (0, 1, 63, 64, 65, 513, 32768):
            tiles = list(query_tiles(length))
            self.assertEqual(sum(part.stop - part.start for part in tiles), length)
            self.assertTrue(all(part.stop - part.start <= QUERY_TILE for part in tiles))
            self.assertEqual(
                [part.start for part in tiles], list(range(0, length, QUERY_TILE))
            )

    def test_bf16_attention_matches_transformers(self):
        generator = torch.Generator().manual_seed(425)
        for sliding, width in ((True, 256), (False, 512)):
            vm = relax.VirtualMachine(
                relax.build(lower_attention_tile(sliding, width), target="llvm"),
                tvm.cpu(),
            )
            for queries, keys in ((1, 1), (2, 2), (1, 7), (3, 7), (7, 7), (64, 65)):
                with (
                    self.subTest(sliding=sliding, queries=queries, keys=keys),
                    torch.no_grad(),
                ):
                    query = torch.randn(
                        1, QUERY_HEADS, queries, width, generator=generator
                    ).bfloat16()
                    key = torch.randn(
                        1, KV_HEADS, keys, width, generator=generator
                    ).bfloat16()
                    value = torch.randn(
                        1, KV_HEADS, keys, width, generator=generator
                    ).bfloat16()
                    valid = torch.ones(1, keys, dtype=torch.int32)
                    if keys == 7:
                        valid[0, -1] = 0
                    if keys == 2:
                        valid.zero_()
                    start = torch.tensor(keys - queries, dtype=torch.int32)
                    q_pos = torch.arange(queries) + start
                    k_pos = torch.arange(keys)
                    mask_fn = (
                        sliding_window_causal_mask_function(512)
                        if sliding
                        else causal_mask_function
                    )
                    allowed = mask_fn(
                        torch.tensor(0), torch.tensor(0), q_pos[:, None], k_pos[None, :]
                    )
                    allowed = allowed & valid[:, None, None, :].bool()
                    bias = torch.zeros(allowed.shape, dtype=torch.bfloat16).masked_fill(
                        ~allowed, torch.finfo(torch.bfloat16).min
                    )
                    module = SimpleNamespace(
                        num_key_value_groups=4, head_dim=width, training=False
                    )
                    expected = (
                        eager_attention_forward(
                            module, query, key, value, bias, scaling=1.0
                        )[0]
                        .float()
                        .numpy()
                    )
                    arguments = (
                        query.float(),
                        key.float(),
                        value.float(),
                        valid,
                        start,
                    )
                    actual = vm["main"](
                        *[tvm.runtime.tensor(t.numpy()) for t in arguments]
                    ).numpy()
                    difference = np.abs(bf16_order(actual) - bf16_order(expected))
                    self.assertLessEqual(int(difference.max()), 1)

    def test_webgpu_shader_generation_without_a_gpu(self):
        target = tvm.target.Target("webgpu", host="llvm")
        for sliding, width in ((True, 256), (False, 512)):
            with (
                self.subTest(sliding=sliding),
                tvm.transform.PassContext(
                    disabled_pass=["StaticPlanBlockMemory", "FuseOps"]
                ),
            ):
                executable = relax.build(
                    lower_attention_tile(sliding, width), target=target
                )
                shaders = [
                    part
                    for host in executable.mod.imports
                    for part in host.imports
                    if part.kind == "webgpu"
                ]
                self.assertTrue(shaders)
                self.assertTrue(all(shader.inspect_source() for shader in shaders))
                for shader in shaders:
                    self.assertNotRegex(shader.inspect_source(), r"\bi8\b")

    def test_multiple_tiles_match_complete_causal_attention(self):
        generator = torch.Generator().manual_seed(46)
        length, width = 65, 256
        query = torch.randn(
            1, QUERY_HEADS, length, width, generator=generator
        ).bfloat16()
        key = torch.randn(1, KV_HEADS, length, width, generator=generator).bfloat16()
        value = torch.randn(1, KV_HEADS, length, width, generator=generator).bfloat16()
        valid = torch.ones(1, length, dtype=torch.int32)
        positions = torch.arange(length)
        allowed = sliding_window_causal_mask_function(512)(
            torch.tensor(0), torch.tensor(0), positions[:, None], positions[None, :]
        )
        bias = torch.zeros(allowed.shape, dtype=torch.bfloat16).masked_fill(
            ~allowed, torch.finfo(torch.bfloat16).min
        )
        module = SimpleNamespace(num_key_value_groups=4, head_dim=width, training=False)
        expected = (
            eager_attention_forward(module, query, key, value, bias, scaling=1.0)[0]
            .float()
            .numpy()
        )
        vm = relax.VirtualMachine(
            relax.build(lower_attention_tile(True, width), target="llvm"), tvm.cpu()
        )
        outputs = []
        for part in query_tiles(length):
            arguments = (
                query[:, :, part].float(),
                key.float(),
                value.float(),
                valid,
                torch.tensor(part.start, dtype=torch.int32),
            )
            outputs.append(
                vm["main"](*[tvm.runtime.tensor(t.numpy()) for t in arguments]).numpy()
            )
        actual = np.concatenate(outputs, axis=1)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLessEqual(
            int(np.abs(bf16_order(actual) - bf16_order(expected)).max()), 1
        )

    def test_sliding_window_boundary(self):
        width, keys = 256, 513
        query = torch.zeros(1, QUERY_HEADS, 2, width)
        key = torch.zeros(1, KV_HEADS, keys, width)
        value = torch.zeros_like(key)
        value[:, :, 0, :] = 1
        valid = torch.ones(1, keys, dtype=torch.int32)
        vm = relax.VirtualMachine(
            relax.build(lower_attention_tile(True, width), target="llvm"), tvm.cpu()
        )
        arguments = (query, key, value, valid, torch.tensor(511, dtype=torch.int32))
        actual = vm["main"](*[tvm.runtime.tensor(t.numpy()) for t in arguments]).numpy()
        np.testing.assert_array_equal(
            actual[:, 0], np.full((1, QUERY_HEADS, width), 1 / 512)
        )
        np.testing.assert_array_equal(actual[:, 1], np.zeros((1, QUERY_HEADS, width)))


if __name__ == "__main__":
    unittest.main()

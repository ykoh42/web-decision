"""CPU comparisons with Transformers' own Gemma 4 attention and masks."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import tvm
from causal_attention import KV_HEADS, QUERY_HEADS, lower_attention
from transformers.masking_utils import (
    causal_mask_function,
    sliding_window_causal_mask_function,
)
from transformers.models.gemma4.modeling_gemma4 import eager_attention_forward
from tvm import relax


class AttentionTests(unittest.TestCase):
    def test_webgpu_shader_generation_without_a_gpu(self):
        target = tvm.target.Target("webgpu", host="llvm")
        for sliding, width in ((True, 256), (False, 512)):
            with (
                self.subTest(sliding=sliding),
                tvm.transform.PassContext(
                    disabled_pass=["StaticPlanBlockMemory", "FuseOps"]
                ),
            ):
                executable = relax.build(lower_attention(sliding, width), target=target)
                shaders = [
                    part
                    for host in executable.mod.imports
                    for part in host.imports
                    if part.kind == "webgpu"
                ]
                self.assertTrue(shaders)
                self.assertTrue(all(shader.inspect_source() for shader in shaders))

    def test_dynamic_attention_against_transformers(self):
        generator = torch.Generator().manual_seed(712)
        for sliding, width in ((True, 256), (False, 512)):
            vm = relax.VirtualMachine(
                relax.build(lower_attention(sliding, width), target="llvm"), tvm.cpu()
            )
            for queries, keys in ((1, 1), (2, 2), (7, 7), (1, 7), (2, 7)):
                with (
                    self.subTest(sliding=sliding, queries=queries, keys=keys),
                    torch.no_grad(),
                ):
                    query = torch.randn(
                        1, QUERY_HEADS, queries, width, generator=generator
                    )
                    key = torch.randn(1, KV_HEADS, keys, width, generator=generator)
                    value = torch.randn(1, KV_HEADS, keys, width, generator=generator)
                    valid = torch.ones(1, keys, dtype=torch.int32)
                    if keys == 7:
                        valid[0, -2:] = 0
                    start = torch.tensor(keys - queries, dtype=torch.int32)
                    query_positions = torch.arange(queries) + start
                    key_positions = torch.arange(keys)
                    mask_fn = (
                        sliding_window_causal_mask_function(512)
                        if sliding
                        else causal_mask_function
                    )
                    allowed = mask_fn(
                        torch.tensor(0),
                        torch.tensor(0),
                        query_positions[:, None],
                        key_positions[None, :],
                    )
                    allowed = allowed & valid[:, None, None, :].bool()
                    bias = torch.where(allowed, 0.0, torch.finfo(torch.float32).min)
                    module = SimpleNamespace(
                        num_key_value_groups=4, head_dim=width, training=False
                    )
                    expected = eager_attention_forward(
                        module, query, key, value, bias, scaling=1.0
                    )[0].numpy()
                    actual = vm["main"](
                        *[
                            tvm.runtime.tensor(t.numpy())
                            for t in (query, key, value, valid, start)
                        ]
                    ).numpy()
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

    def test_sliding_left_boundary(self):
        vm = relax.VirtualMachine(
            relax.build(lower_attention(True, 256), target="llvm"), tvm.cpu()
        )
        length = 513
        query = np.zeros((1, QUERY_HEADS, 2, 256), dtype="float32")
        key = np.zeros((1, KV_HEADS, length, 256), dtype="float32")
        value = np.zeros_like(key)
        value[:, :, 0, :] = 1.0
        valid = np.ones((1, length), dtype="int32")
        start = np.array(511, dtype="int32")
        observed = vm["main"](
            *[tvm.runtime.tensor(t) for t in (query, key, value, valid, start)]
        ).numpy()
        np.testing.assert_allclose(observed[0, 0, :, :], 1 / 512, rtol=1e-5, atol=1e-7)
        np.testing.assert_array_equal(observed[0, 1, :, :], 0)


if __name__ == "__main__":
    unittest.main()

"""CPU checks against the upstream pointer head using its pinned weights."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import tvm
from pointer_head import HIDDEN, POINTER, load_head, lower_head
from safetensors.torch import load_file
from strands_decider.modeling import PointerHead as UpstreamPointerHead
from tvm import relax


class PointerHeadTests(unittest.TestCase):
    def test_webgpu_shader_generation_without_a_gpu(self):
        module, _ = lower_head(load_head(Path(os.environ["E4B_V1_HEAD"])))
        target = tvm.target.Target("webgpu", host="llvm")
        with tvm.transform.PassContext(
            disabled_pass=["StaticPlanBlockMemory", "FuseOps"]
        ):
            executable = relax.build(module, target=target)
        shaders = [
            part
            for host in executable.mod.imports
            for part in host.imports
            if part.kind == "webgpu"
        ]
        self.assertTrue(shaders)
        self.assertTrue(all(shader.inspect_source() for shader in shaders))

    def test_rejects_unpinned_head(self):
        with tempfile.NamedTemporaryFile() as stream:
            stream.write(b"not a checkpoint")
            stream.flush()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_head(stream.name)

    def test_dynamic_options_against_official_head(self):
        path = Path(os.environ["E4B_V1_HEAD"])
        actual_head = load_head(path)
        reference = UpstreamPointerHead(HIDDEN, dim=POINTER, dropout=0.05).eval()
        reference.load_state_dict(load_file(str(path), device="cpu"), strict=True)
        module, params = lower_head(actual_head)
        vm = relax.VirtualMachine(relax.build(module, target="llvm"), tvm.cpu())
        weights = [tvm.runtime.tensor(value.numpy()) for value in params]
        generator = torch.Generator().manual_seed(928)
        for count in (1, 2, 24, 255, 256):
            with self.subTest(options=count), torch.no_grad():
                decide = torch.randn(1, HIDDEN, generator=generator)
                options = torch.randn(1, count, HIDDEN, generator=generator)
                expected = reference(decide, options).numpy()
                observed = vm["main"](
                    tvm.runtime.tensor(decide.numpy()),
                    tvm.runtime.tensor(options.numpy()),
                    *weights,
                ).numpy()
                self.assertEqual(observed.shape, (1, count))
                np.testing.assert_allclose(observed, expected, rtol=2e-4, atol=2e-4)
                np.testing.assert_array_equal(observed.argmax(-1), expected.argmax(-1))


if __name__ == "__main__":
    unittest.main()

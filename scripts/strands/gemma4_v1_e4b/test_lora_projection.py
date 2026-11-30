"""Compare the imported E4B query projection to PEFT with real weights."""

import os
import unittest

import numpy as np
import torch
import tvm
from lora_projection import HIDDEN, load_projection, lower_projection
from tvm import relax


class QueryProjectionTests(unittest.TestCase):
    def test_webgpu_shader_generation_without_a_gpu(self):
        model = load_projection(os.environ["E4B_BASE"], os.environ["E4B_ADAPTER"])
        module, _ = lower_projection(model)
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

    def test_dynamic_projection_matches_peft(self):
        generator = torch.Generator().manual_seed(920)
        for layer, width in ((0, 2048), (5, 4096), (24, 2048), (29, 4096)):
            model = load_projection(
                os.environ["E4B_BASE"], os.environ["E4B_ADAPTER"], layer
            )
            module, parameters = lower_projection(model)
            vm = relax.VirtualMachine(relax.build(module, target="llvm"), tvm.cpu())
            weights = [tvm.runtime.tensor(value.numpy()) for value in parameters]
            for length in (1, 2, 7):
                with self.subTest(layer=layer, length=length), torch.no_grad():
                    hidden = torch.randn(1, length, HIDDEN, generator=generator)
                    expected = model(hidden).numpy()
                    actual = vm["main"](
                        tvm.runtime.tensor(hidden.numpy()), *weights
                    ).numpy()
                    self.assertEqual(actual.shape, (1, length, width))
                    np.testing.assert_allclose(actual, expected, rtol=3e-4, atol=3e-4)


if __name__ == "__main__":
    unittest.main()

"""Compile the E4B-shaped TVM components without a WebGPU device."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import transformers
import tvm
from build_e4b_artifacts import stage_assets
from concat_ir import build as build_concat
from decoder_family_ir import load_layer
from image_embedding_ir import build_image_embedding_ir
from model_partition import partition_model
from per_layer_ir import build_per_layer_ir
from prepare_e4b_source import FILE_PINS
from query_attention_tir import make_parallel_gpu_prim_func
from query_families import build_kv, build_query, query_attention
from readout_ir import build as build_readout
from readout_ir import make_readout_kernels
from slice_ir import build as build_slice
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder
from transpose_reuse_ir import tail
from tvm import relax, tirx
from tvm.relax.frontend.torch import from_exported_program
from vision_graphs import load_source
from webgpu_grid import guard_model_grids
from word_embedding_ir import build as build_word

BASE = os.environ.get("WEB_DECISION_TEST_E4B_BASE")
TARGET = tvm.target.Target("webgpu", host="llvm")


def shader_source(module):
    pipeline = tvm.transform.Sequential(
        [relax.get_default_pipeline(TARGET), guard_model_grids]
    )
    with tvm.transform.PassContext(disabled_pass=["StaticPlanBlockMemory", "FuseOps"]):
        executable = relax.build(module, target=TARGET, relax_pipeline=pipeline)
    return "\n".join(
        shader.inspect_source()
        for host in executable.mod.imports
        for shader in host.imports
        if shader.kind == "webgpu"
    )


def reference_attention(query, key, value, valid, split, start):
    rows = []
    for position, query_row in enumerate(query[0], start=start):
        allowed = [
            i
            for i, valid_key in enumerate(valid[0])
            if valid_key and (position >= split or i < split)
        ]
        heads = []
        for head, row in enumerate(query_row):
            if not allowed:
                heads.append(torch.zeros_like(row))
                continue
            key_head = key[0, head // 4, allowed].double()
            value_head = value[0, head // 4, allowed].double()
            scores = torch.mv(key_head, row.double())
            heads.append(torch.mv(value_head.T, scores.softmax(0)).float())
        rows.append(torch.stack(heads))
    return torch.stack(rows).unsqueeze(0)


class E4BConversionTest(unittest.TestCase):
    def test_grouped_attention_and_prefix_masks_match_cpu_reference(self):
        generator = torch.Generator().manual_seed(54)
        for width in (256, 512):
            query = torch.randn(1, 3, 8, width, generator=generator) / width**0.5
            key = torch.randn(1, 2, 11, width, generator=generator)
            value = torch.randn(1, 2, 11, width, generator=generator)
            value[:, 1] += 2
            for split, start, mask in (
                (4, 3, [0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1]),
                (0, 7, [1] * 11),
                (4, 3, [0] * 11),
                (4, 3, [0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1]),
            ):
                with self.subTest(width=width, split=split, start=start, mask=mask):
                    valid = torch.tensor([mask], dtype=torch.int32)
                    metadata = torch.tensor([split, start], dtype=torch.int32)
                    actual = query_attention(query, key, value, valid, metadata)
                    expected = reference_attention(
                        query, key, value, valid, split, start
                    )
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_grouped_attention_compiles_for_both_head_widths(self):
        for width in (256, 512):
            with self.subTest(width=width):
                function = make_parallel_gpu_prim_func(
                    width,
                    None,
                    max_shared_storage_bytes=16384,
                    separate_query_rows=True,
                    kv_heads=2,
                ).with_attr("global_symbol", "online_parallel")
                executable = tvm.compile(
                    tvm.IRModule({"online_parallel": function}), target=TARGET
                )
                shader = next(
                    part for part in executable.mod.imports if part.kind == "webgpu"
                )
                code = shader.inspect_source()
                for name in ("key_ptr[", "value_ptr["):
                    accesses = [line for line in code.splitlines() if name in line]
                    self.assertEqual(len(accesses), 1)
                    self.assertIn("& 7i)>>2u) * podArgs.sequence", accesses[0])
        with self.assertRaisesRegex(ValueError, "evenly divide"):
            make_parallel_gpu_prim_func(256, None, kv_heads=3)

    def test_width_dependent_word_and_concat_compile(self):
        word = build_word(2560)
        self.assertEqual(int(word["packed_main"].ret_ty.shape.values[-1]), 2560)
        self.assertIn("5.050000e+01f", shader_source(word))
        self.assertIn("@compute", shader_source(build_concat(2560)))

    def test_image_insert_and_slice_compile_for_e4b(self):
        self.assertIn("@compute", shader_source(build_slice(2560)))
        self.assertIn("@compute", shader_source(build_image_embedding_ir(width=2560)))
        graph = build_image_embedding_ir(cpu=True, width=2560)
        exec = relax.build(graph, target="llvm")
        vm = relax.VirtualMachine(exec, tvm.cpu())
        generator = np.random.default_rng(8)
        hidden = generator.standard_normal((1, 5, 2560), dtype=np.float32)
        image = generator.standard_normal((2, 2560), dtype=np.float32)
        start = tvm.runtime.tensor(np.array([2], dtype=np.int32))
        actual = vm["main"](
            tvm.runtime.tensor(hidden), tvm.runtime.tensor(image), start
        )
        expected = hidden.copy()
        expected[:, 2:4, :] = torch.from_numpy(image).to(torch.bfloat16).float().numpy()
        np.testing.assert_array_equal(actual.numpy(), expected)

    def test_host_readout_preserves_all_255_logits_for_e4b(self):
        _, _, accumulate = make_readout_kernels(2560)
        module = tirx.build(
            accumulate.with_attr("global_symbol", "readout"), target="llvm"
        )
        generator = torch.Generator().manual_seed(18)
        hidden = torch.rand(1, 2560, generator=generator).to(torch.bfloat16).float()
        weights = (torch.rand(255, 2560, generator=generator) - 0.5).to(torch.bfloat16)
        packed = weights.view(torch.int16).numpy().view(np.uint32).reshape(-1)
        output = tvm.runtime.empty((1, 255), "float32")
        module["readout"](
            tvm.runtime.tensor(hidden.numpy()), tvm.runtime.tensor(packed), output
        )
        reference = (hidden.double() @ weights.double().T).float().to(torch.bfloat16)
        np.testing.assert_array_equal(output.numpy(), reference.float().numpy())

    def test_package_retains_the_full_checkpoint_byte_count(self):
        expected_bytes, expected_digest = FILE_PINS["model.safetensors"]
        subset_receipt = {"subset": {"bytes": 1190841216, "sha256": "1" * 64}}
        rope = SimpleNamespace(
            sliding_attention_inv_freq=torch.zeros(128),
            full_attention_inv_freq=torch.zeros(256),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / "staging"
            staging.mkdir()
            (staging / "graph.wasm").write_bytes(b"graph fixture")
            for name in ("LICENSE", "NOTICE", "scoring.bin"):
                (root / name).write_text(name)
            with (
                patch(
                    "build_e4b_artifacts.transformers.AutoConfig.from_pretrained",
                    return_value=SimpleNamespace(text_config=None),
                ),
                patch(
                    "build_e4b_artifacts.Gemma4TextRotaryEmbedding", return_value=rope
                ),
            ):
                stage_assets(
                    staging,
                    {"bytes": expected_bytes, "sha256": expected_digest},
                    [],
                    {},
                    root,
                    root / "scoring.bin",
                    subset_receipt,
                )
            package = json.loads((staging / "gemma4-v2-e4b.json").read_text())
            self.assertEqual(
                package["checkpointVerification"],
                {"method": "complete-sha256", "bytes": expected_bytes},
            )
            self.assertEqual(package["checkpointSha256"], expected_digest)
            self.assertEqual(package["conversionSubset"], subset_receipt)


@unittest.skipUnless(BASE, "Opt in with the cached Google E4B base checkpoint")
class CachedE4BBaseConversionTest(unittest.TestCase):
    def test_four_query_families_and_two_kv_producers_compile(self):
        base = Path(BASE)
        for index, width, shared in (
            (0, 256, False),
            (5, 512, False),
            (24, 256, True),
            (29, 512, True),
        ):
            with self.subTest(index=index):
                config, block, _, actual_shared = load_layer(base, index)
                self.assertEqual(
                    (config.hidden_size, config.num_key_value_heads), (2560, 2)
                )
                self.assertEqual(
                    (block.self_attn.head_dim, actual_shared), (width, shared)
                )
                self.assertIn("@compute", shader_source(build_query(block, width)))
                if not shared:
                    self.assertIn("@compute", shader_source(build_kv(block, width)))

    def test_cached_e4b_final_norm_compiles(self):
        module, _, _ = build_readout(
            Path(BASE), np.zeros((1, 7, 2560), dtype=np.float32), host_readout=True
        )
        self.assertEqual(int(module["packed_main"].ret_ty.shape.values[-1]), 2560)
        self.assertIn("@compute", shader_source(module))

    def test_ffn_ple_and_vision_projection_compile(self):
        base = Path(BASE)
        config, block, scale, _ = load_layer(base, 0)
        hidden = torch.zeros(1, 7, config.hidden_size)
        per_layer = torch.zeros(1, 7, config.hidden_size_per_layer_input)
        ffn, _ = tail(block, hidden, per_layer, scale)
        self.assertIn("@compute", shader_source(partition_model(ffn, "main")))
        projection = partition_model(build_per_layer_ir(base), "float_main")
        self.assertIn("@compute", shader_source(projection))
        model_config = transformers.AutoConfig.from_pretrained(
            str(base), local_files_only=True
        )
        vision = Gemma4MultimodalEmbedder(model_config.vision_config, config).eval()
        load_source(vision, base, "model.embed_vision.")
        self.assertEqual(tuple(vision.embedding_projection.weight.shape), (2560, 768))
        tokens = torch.export.Dim("tokens", min=1, max=280)
        program = torch.export.export(
            vision, (torch.zeros(2, 768),), dynamic_shapes=({0: tokens},)
        )
        module = from_exported_program(
            program, keep_params_as_input=True, unwrap_unit_return_tuple=True
        )
        module, _ = relax.frontend.detach_params(module)
        self.assertIn("@compute", shader_source(partition_model(module, "main")))


if __name__ == "__main__":
    unittest.main()

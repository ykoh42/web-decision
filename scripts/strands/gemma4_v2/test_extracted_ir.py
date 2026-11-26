"""Check that extracted graph construction preserves the existing model IR."""

import unittest

import tvm
from packed_parameters import make_unpack as new_unpack
from probe_dynamic_rope import build as old_rotary
from probe_dynamic_vision_pool import Pool as old_pool
from probe_dynamic_word import build as old_word
from probe_layer0 import make_unpack as old_unpack
from rotary_ir import build as new_rotary
from vision_pool_ir import Pool as new_pool
from word_embedding_ir import build as new_word


class ExtractedIrTest(unittest.TestCase):
    def assert_extraction_matches_probe(self, original, extracted, entries):
        # The historical probes recorded a 131,072-token forecast. The deployed
        # graph admits dynamic context after checking the device's allocation limits.
        for name in entries:
            before = original[name]
            bounds = dict(before.attrs["tir_var_upper_bound"])
            self.assertEqual(int(bounds.pop("length")), 131072)
            updated = (
                before.with_attr("tir_var_upper_bound", bounds)
                if bounds
                else before.without_attr("tir_var_upper_bound")
            )
            original.update_func(original.get_global_var(name), updated)
        tvm.ir.assert_structural_equal(original, extracted, map_free_vars=True)

    def test_rotary_matches_probe_without_retired_context_bound(self):
        self.assert_extraction_matches_probe(
            old_rotary(),
            new_rotary(),
            ("local_cos", "local_sin", "global_cos", "global_sin"),
        )

    def test_word_matches_probe_without_retired_context_bound(self):
        self.assert_extraction_matches_probe(old_word(), new_word(), ("packed_main",))

    def test_vision_pool_remains_structurally_equal(self):
        tvm.ir.assert_structural_equal(old_pool, new_pool, map_free_vars=True)

    def test_unpack_shapes(self):
        for shape in ((256,), (1536,), (256, 1536), (1536, 6144)):
            tvm.ir.assert_structural_equal(
                old_unpack(shape), new_unpack(shape), map_free_vars=True
            )


if __name__ == "__main__":
    unittest.main()

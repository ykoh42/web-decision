"""Check real E4B adapter bindings, including shared KV layer boundaries."""

import os
import unittest

from inventory import projection_keys, read_shapes, validate_shapes


class InventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = read_shapes(os.environ["E4B_BASE"])
        cls.adapter = read_shapes(os.environ["E4B_ADAPTER"])

    def test_exact_adapter_and_base_shapes(self):
        self.assertEqual(validate_shapes(self.base, self.adapter), 258)
        self.assertEqual(len(projection_keys(23)), 7)
        self.assertEqual(len(projection_keys(24)), 5)
        self.assertEqual(len(projection_keys(41)), 5)
        for index in (-1, 42):
            with self.assertRaises(ValueError):
                projection_keys(index)

    def test_missing_or_misaligned_projection_rejected(self):
        key = "base_model.model.layers.5.self_attn.q_proj.lora_B.weight"
        altered = dict(self.adapter)
        altered[key] = ([2048, 48], "F32")
        with self.assertRaisesRegex(ValueError, "LoRA B shape"):
            validate_shapes(self.base, altered)
        del altered[key]
        with self.assertRaisesRegex(ValueError, "Missing projection"):
            validate_shapes(self.base, altered)
        altered = dict(self.adapter)
        altered["unexpected.weight"] = ([1], "F32")
        with self.assertRaisesRegex(ValueError, "Unexpected or missing"):
            validate_shapes(self.base, altered)


if __name__ == "__main__":
    unittest.main()

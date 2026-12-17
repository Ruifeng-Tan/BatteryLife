import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_provider.data_loader import Dataset_original
from evaluate_trace import metrics, unpack


class LoaderTests(unittest.TestCase):
    def test_unlabelled_cell_is_skipped(self):
        reader = Dataset_original.__new__(Dataset_original)
        with patch.object(reader, "read_cell_data_according_to_prefix", return_value=({}, None)):
            self.assertEqual(reader.read_samples_from_one_cell("no_label.pkl"), (None,) * 5)

    def test_short_cell_keeps_its_own_label(self):
        masks = np.tri(3)
        curves = np.arange(2 * 3 * 3 * 20).reshape(2, 3, 3, 20)
        data = SimpleNamespace(
            total_curve_attn_masks=[*masks[:2], *masks],
            total_charge_discharge_curves=[curves[0]] * 2 + [curves[1]] * 3,
            unique_labels=[123, 456],
        )
        x, y, lengths = unpack(data)
        np.testing.assert_array_equal(x, curves)
        np.testing.assert_array_equal(np.repeat(y, lengths), [123, 123, 456, 456, 456])
        data.total_curve_attn_masks[-1] = masks[1]
        with self.assertRaises(ValueError):
            unpack(data)

    def test_inclusive_threshold(self):
        mape, accuracy = metrics(np.array([85, 115, 116]), np.array([100, 100, 100]))
        self.assertAlmostEqual(mape, 0.46 / 3)
        self.assertAlmostEqual(accuracy, 2 / 3)


if __name__ == "__main__":
    unittest.main()

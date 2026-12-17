import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from data_provider.data_loader import Dataset_original
from evaluate_trace import forecast, load_split, main, metrics, unpack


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
            raw_labels=[123, 123, 456, 456, 456],
        )
        x, y, lengths = unpack(data)
        np.testing.assert_array_equal(x, curves)
        np.testing.assert_array_equal(np.repeat(y, lengths), [123, 123, 456, 456, 456])
        with patch.object(data, "unique_labels", [456, 123]):
            with self.assertRaisesRegex(ValueError, "Prefix labels"):
                unpack(data)
        data.total_curve_attn_masks[-1] = masks[1]
        with self.assertRaises(ValueError):
            unpack(data)

    def test_inclusive_threshold(self):
        mape, accuracy = metrics(np.array([85, 115, 116]), np.array([100, 100, 100]))
        self.assertAlmostEqual(mape, 0.46 / 3)
        self.assertAlmostEqual(accuracy, 2 / 3)

    def test_bad_loader_inputs_cannot_produce_a_score(self):
        data = SimpleNamespace(total_curve_attn_masks=[])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            unpack(data)
        data.total_curve_attn_masks = [[1]]
        data.unique_labels = data.raw_labels = [200]
        data.total_charge_discharge_curves = [np.full((1, 3, 20), np.inf)]
        with self.assertRaisesRegex(ValueError, "finite curves"):
            unpack(data)

    def test_each_rotating_split_uses_its_own_validation_labels(self):
        def forecast(split, part, seed, ensemble, checkpoints):
            y = {42: 100, 2021: 200, 2024: 300}[seed]
            return np.arange(100, 1000, 100)[None, :], np.array([y]), np.array([1])

        with patch("sys.argv", ["evaluate_trace.py", "--dataset", "CALB", "--ensemble"]), \
                patch("evaluate_trace.load_split"), \
                patch("evaluate_trace.forecast", side_effect=forecast), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            main()
        before, after = log.getvalue().split("Test: seed")
        for seed, model in [(42, "Trace-Kernel"), (2021, "Trace-Nearest"), (2024, "Voltage")]:
            self.assertIn(f"Validation weights {seed} Global {{'{model}': 1.0}}", before)
        blends = [line.split() for line in after.splitlines()
                  if line.startswith(("42 ", "2021 ", "2024 ")) and "Global" in line]
        self.assertEqual(len(blends), 3)
        self.assertTrue(all(row[-2:] == ["0.000000", "1.000000"] for row in blends))

    def test_reuse_queries_only_within_the_same_partition(self):
        labels = {"train": 300, "val": 200, "test": 400}
        calls = []

        def dataset(args, flag, **kwargs):
            calls.append(flag)
            return SimpleNamespace(
                train_files=["a"], val_files=["b"], test_files=["c"],
                return_label_scaler=lambda: None, return_life_class_scaler=lambda: None,
                total_curve_attn_masks=[[1]],
                total_charge_discharge_curves=[np.zeros((1, 3, 20))],
                unique_labels=[labels[flag]], raw_labels=[labels[flag]],
            )

        with patch("evaluate_trace.Dataset_original", side_effect=dataset):
            split = load_split(".", "MIX_large", 2021)
            _, val_y, _ = forecast(split, "val", 2021, False)
            self.assertEqual(val_y.item(), labels["val"])
            for seed in (42, 2021, 2024):
                _, test_y, _ = forecast(split, "test", seed, False)
                self.assertEqual(test_y.item(), labels["test"])
        self.assertEqual(calls, ["train", "val", "test"])

    def test_fixed_split_weights_are_frozen_before_test(self):
        def run(test_life):
            events = []

            def forecast(split, part, seed, ensemble, checkpoints):
                events.append((part, seed))
                predictions = np.tile(np.arange(100, 1000, 100), (3, 1))
                life = 150 if part == "val" else test_life
                return predictions, np.full(3, life), np.array([1, 11, 31])

            with patch("sys.argv", ["evaluate_trace.py", "--dataset", "MIX_large", "--ensemble"]), \
                    patch("evaluate_trace.load_split") as load, \
                    patch("evaluate_trace.forecast", side_effect=forecast), \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                main()
            load.assert_called_once_with("./dataset", "MIX_large", 2021)
            self.assertEqual(events, [("val", 2021), ("test", 42), ("test", 2021), ("test", 2024)])
            return log.getvalue().split("Test: seed")

        before, after = run(220)
        changed_before, changed_after = run(600)
        self.assertIn("Validation weights 2021 Global", before)
        self.assertEqual(before, changed_before)
        self.assertNotEqual(after, changed_after)


if __name__ == "__main__":
    unittest.main()

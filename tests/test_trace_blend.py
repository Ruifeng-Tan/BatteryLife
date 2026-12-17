import unittest

import numpy as np

from models.TraceBlend import apply_blends, fit_blends


class TraceBlendTests(unittest.TestCase):
    def test_equal_split_weight_instead_of_pooled_error(self):
        long = (np.tile([100, 110], (10, 1)), np.full(10, 100), np.arange(1, 11))
        short = ([[120, 100]], [100], [1])
        weights = fit_blends([long, short])
        np.testing.assert_array_equal(weights["Global"], [0, 1])
        np.testing.assert_array_equal(weights["Segmented"], [[0, 1]] * 3)

    def test_segment_boundaries_and_original_order(self):
        k = np.array([31, 1, 11, 100, 30, 10])
        pred = np.tile([100, 200, 300], (6, 1))
        y = np.array([300, 100, 200, 300, 200, 100])
        weights = fit_blends([(pred, y, k)])
        out = apply_blends(pred, k, weights)
        np.testing.assert_allclose(out["Segmented"], y)
        np.testing.assert_allclose(out["Global"], pred @ weights["Global"])

    def test_integer_grid_and_maximum_support(self):
        weights = fit_blends([([[100, 400]], [200], [1])])
        np.testing.assert_allclose(weights["Global"], [.67, .33])
        pred = 100 + 100 * np.eye(8)
        weights = fit_blends([(pred, np.full(8, 120), np.arange(1, 9))])
        for w in np.vstack([weights["Global"], weights["Segmented"]]):
            self.assertLessEqual(np.count_nonzero(w), 5)
            self.assertTrue((w >= 0).all())
            self.assertAlmostEqual(w.sum(), 1)
            np.testing.assert_allclose(w * 100, np.round(w * 100))

    def test_invalid_inputs(self):
        good = ([[100, 110]], [105], [5])
        for splits in ([], [([[100]], [0], [1])], [([[np.nan]], [200], [1])],
                       [good, ([[50]], [100], [1])], [([[25]], [50], [1.5])]):
            with self.subTest(splits=splits), self.assertRaises(ValueError):
                fit_blends(splits)
        weights = fit_blends([good])
        for bad in ([1], [1, 1], [-1, 2], [np.nan, 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                apply_blends(good[0], good[2], dict(weights, Global=bad))


if __name__ == "__main__":
    unittest.main()

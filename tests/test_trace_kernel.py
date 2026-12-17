import unittest

import numpy as np

from models.TraceKernel import trace_predictions, tree_predictions


class TraceKernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.train = rng.normal(size=(8, 6, 3, 40))
        self.query = rng.normal(size=(3, 6, 3, 40))
        self.life = np.arange(100, 900, 100)
        self.lengths = np.full(8, 6)

    def test_prefix_matches_direct_calculation(self):
        preds = trace_predictions(self.train, self.life, self.lengths, self.query)
        for k in (1, 3, 6):
            delta = self.train[:, :k] - self.query[0, :k]
            d = (delta ** 2).sum(axis=(1, 2, 3)) / k
            w = np.exp(-d / (0.65 * d.min()))
            self.assertAlmostEqual(preds[0, k - 1, 0], np.average(self.life, weights=w))

    def test_future_and_other_queries_cannot_change_a_prediction(self):
        changed = self.query.copy()
        changed[0, 3:] *= 100
        changed[1:] *= -5
        for model, extra in [(trace_predictions, ()), (tree_predictions, (42,))]:
            with self.subTest(model=model.__name__):
                args = (self.train, self.life, self.lengths)
                a = model(*args, self.query, *extra)
                b = model(*args, changed, *extra)
                np.testing.assert_allclose(a[0, :3], b[0, :3])

    def test_exact_ties_and_missing_reference_prefixes(self):
        train = self.train[:2].copy()
        train[1] = train[0]
        preds = trace_predictions(train, self.life[:2], np.array([3, 5]), train[:1])
        np.testing.assert_allclose(preds[0, :3], 150)
        np.testing.assert_allclose(preds[0, 3:], 200)


if __name__ == "__main__":
    unittest.main()

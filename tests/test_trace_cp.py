import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from evaluate_trace import main
from models.TraceCP import cp_predictions, load_model


class SumModel(torch.nn.Module):
    """Deliberately ignore the mask, as CPMLP does."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, curves, mask):
        return self.scale * curves.sum((1, 2, 3))


class CheckpointTests(unittest.TestCase):
    def test_only_observed_prefixes_in_cell_order(self):
        x = np.array([[1, 2, 1000], [4, 5, 6]], dtype=np.float32)[:, :, None, None]
        p = cp_predictions(SumModel(), x, [2, 3], [100, 200])
        np.testing.assert_array_equal(p, 150 + 50 * np.array([1, 3, 4, 9, 15]))

    def test_wrong_seed_or_split_is_rejected_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(model="CPMLP", dataset="CALB", seed=2021)
            (Path(folder) / "args.json").write_text(json.dumps(config))
            for split, seed in [("CALB42", 42), ("CALB", 42), ("NAion", 2021)]:
                with self.assertRaisesRegex(ValueError, "Expected CPMLP"):
                    load_model(folder, "CPMLP", split, seed)

    def test_single_seed_blends_both_networks_on_validation(self):
        calls = []

        def forecast(split, part, seed, ensemble, checkpoints):
            calls.append((part, seed))
            self.assertEqual(list(checkpoints), ["CPMLP", "CPTransformer"])
            p = np.array([[500] * 9 + [100, 300], [500] * 9 + [300, 100]])
            return p, np.full(2, 200 if part == "val" else 400), np.array([1, 2])

        argv = ["evaluate_trace.py", "--dataset", "MIX_large", "--ensemble",
                "--seed", "42", "--cpmlp", "a", "--cptransformer", "b"]
        with patch("sys.argv", argv), patch("evaluate_trace.load_split"), \
                patch("evaluate_trace.forecast", side_effect=forecast), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            main()
        self.assertEqual(calls, [("val", 42), ("test", 42)])
        before, after = log.getvalue().split("Test: seed")
        self.assertIn("{'CPMLP': 0.5, 'CPTransformer': 0.5}", before)
        self.assertIn("0.500000  0.000000", after)
        self.assertNotIn("+/-", after)

    def test_one_checkpoint_cannot_impersonate_three_seeds(self):
        with patch("sys.argv", ["evaluate_trace.py", "--ensemble", "--cpmlp", "model"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()

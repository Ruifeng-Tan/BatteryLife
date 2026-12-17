"""Use trained BatteryLife checkpoints as optional lifetime predictors."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from models import CPMLP, CPTransformer


def load_model(folder, name, dataset, seed):
    folder = Path(folder)
    cfg = SimpleNamespace(**json.loads((folder / "args.json").read_text(encoding="utf-8")))
    if (cfg.model, cfg.dataset, cfg.seed) != (name, dataset, seed):
        raise ValueError(f"Expected {name} trained on {dataset} with seed {seed} in {folder}")
    if (cfg.seq_len, cfg.early_cycle_threshold, cfg.charge_discharge_length, cfg.output_num) != (1, 100, 300, 1):
        raise ValueError("Expected prefixes 1–100, 300 samples per cycle and one lifetime output")
    model = {"CPMLP": CPMLP, "CPTransformer": CPTransformer}[name].Model(cfg)
    model.load_state_dict(load_file(str(folder / "model.safetensors")))
    return model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def cp_predictions(model, curves, lengths, train_life):
    """Return one EOL per observed prefix in cell-major order."""
    device = next(model.parameters()).device
    steps = torch.arange(curves.shape[1], device=device)
    x = torch.as_tensor(curves, device=device)
    positions = torch.nonzero(steps < torch.as_tensor(lengths, device=device)[:, None])
    predictions = []
    for batch in positions.split(128):
        cells, last = batch.unbind(1)
        mask = steps <= last[:, None]
        # CPMLP flattens all cycles, so passing the attention mask alone is insufficient.
        observed = x[cells].masked_fill(~mask[:, :, None, None], 0)
        predictions.append(model(observed, mask).flatten())
    z = torch.cat(predictions).double().cpu().numpy()
    return z * np.std(train_life) + np.mean(train_life)

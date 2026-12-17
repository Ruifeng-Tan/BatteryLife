"""Fit convex mixtures of EOL forecasts on validation splits."""

import numpy as np


def _inputs(pred, k):
    pred = np.asarray(pred, dtype=float)
    k = np.asarray(k, dtype=float)
    if pred.ndim != 2 or not pred.size or not np.isfinite(pred).all():
        raise ValueError("Expected finite predictions of shape (positions, models)")
    if k.shape != (len(pred),) or not np.isin(k, np.arange(1, 101)).all():
        raise ValueError("Expected one integer prefix length in [1, 100] per position")
    return pred, np.searchsorted([10, 30], k)


def _greedy(blocks):
    # Each split has equal influence, even if some cells have fewer prefixes.
    errors = np.concatenate([block / len(block) for block in blocks])
    counts = np.zeros(errors.shape[1], dtype=int)
    counts[np.abs(errors).sum(axis=0).argmin()] = 100
    while True:
        current = (errors * (counts / 100)).sum(axis=1)
        best = np.abs(current).sum()
        move = None
        active = np.flatnonzero(counts)
        for src in active:
            for dst in range(len(counts)):
                if src == dst:
                    continue
                # With five active models, adding another requires a full swap.
                first = counts[src] if len(active) == 5 and not counts[dst] else 1
                steps = np.arange(first, counts[src] + 1)
                delta = errors[:, dst] - errors[:, src]
                trial = current + (steps[:, None] / 100) * delta
                losses = np.abs(trial).sum(axis=1)
                i = losses.argmin()
                if losses[i] < best - 1e-12:
                    best = losses[i]
                    move = src, dst, steps[i]
        if move is None:
            return counts / 100
        src, dst, step = move
        counts[src] -= step
        counts[dst] += step


def fit_blends(validation):
    """Share weights across (predictions, EOL, prefix lengths) validation tuples.

    Start from the best single model by mean split MAPE. Transfer integer
    percentage points until no pairwise transfer improves that objective.
    Fit separate mixtures at cycles 1–10, 11–30 and 31–100, falling back
    to the global mixture for a segment absent from all validation splits.
    """
    splits = []
    for pred, eol, k in validation:
        pred, segments = _inputs(pred, k)
        eol = np.asarray(eol, dtype=float)
        if eol.shape != (len(pred),) or not np.isfinite(eol).all() or (eol <= 0).any():
            raise ValueError("Expected one finite positive EOL per position")
        if splits and pred.shape[1] != splits[0][0].shape[1]:
            raise ValueError("Model columns must match across splits")
        splits.append((pred / eol[:, None] - 1, segments))
    if not splits:
        raise ValueError("At least one validation split is required")

    overall = _greedy([errors for errors, _ in splits])
    segmented = []
    for i in range(3):
        blocks = [errors[s == i] for errors, s in splits if (s == i).any()]
        segmented.append(_greedy(blocks) if blocks else overall)
    return {"Global": overall, "Segmented": np.stack(segmented)}


def apply_blends(pred, k, weights):
    """Apply fixed weights in the original row order, without access to labels."""
    pred, segments = _inputs(pred, k)
    overall = np.asarray(weights["Global"], dtype=float)
    segmented = np.asarray(weights["Segmented"], dtype=float)
    n = pred.shape[1]
    if overall.shape != (n,) or segmented.shape != (3, n):
        raise ValueError("Weight dimensions do not match model columns")
    for w in (overall, segmented):
        if (w < 0).any() or not np.allclose(w.sum(axis=-1), 1, atol=1e-8, rtol=0):
            raise ValueError("Weights must be nonnegative and sum to one")
    return {
        "Global": (pred * overall).sum(axis=1),
        "Segmented": (pred * segmented[segments]).sum(axis=1),
    }

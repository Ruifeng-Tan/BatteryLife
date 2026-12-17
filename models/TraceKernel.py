"""Predict cell lifetime from the first k charge and discharge cycles."""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesRegressor


TRACE_NAMES = ("Trace-Kernel", "Trace-Nearest", "Voltage", "Current", "Capacity")
TREE_NAMES = ("ExtraTrees", "LogET", "MedianET", "WeightedMedianET")


def _analogues(distances, life, width):
    closest = distances.min(axis=1, keepdims=True)
    weights = np.exp(-(distances - closest) / np.maximum(width * closest, 1e-10))
    return (weights @ life) / weights.sum(axis=1)


def trace_predictions(train, life, lengths, query):
    """Output one prediction per query, prefix and kernel. All widths are fixed."""
    if train.ndim != 4 or train.shape[2] != 3 or train.shape[1:] != query.shape[1:]:
        raise ValueError("Expected matched arrays of shape (cells, cycles, 3, samples)")
    if life.shape != (len(train),) or lengths.shape != life.shape or not len(train):
        raise ValueError("Each training cell needs one life label and one length")
    distances = np.zeros((3, len(query), len(train)))
    result = np.empty((*query.shape[:2], len(TRACE_NAMES)))
    for t in range(train.shape[1]):
        active = lengths > t
        if not active.any():
            # No reference reached this prefix. Retain the last supported estimate.
            if t == 0:
                raise ValueError("Training cells have no observed cycles")
            result[:, t] = result[:, t - 1]
            continue
        for c in range(3):
            distances[c] += cdist(query[:, t, c], train[:, t, c], "sqeuclidean")
        per_channel = distances[:, :, active] / (t + 1)
        total = per_channel.sum(axis=0)
        ref = life[active]
        result[:, t, 0] = _analogues(total, ref, 0.65)
        result[:, t, 1] = _analogues(total, ref, 0.03)
        for c, channel in enumerate(per_channel):
            result[:, t, c + 2] = _analogues(channel, ref, 0.65)
    return result


def _features(curves):
    # Summarize charge and discharge separately within each observed cycle.
    cells, steps, _, samples = curves.shape
    halves = curves.reshape(cells, steps, 6, samples // 2)
    bins = halves.reshape(cells, steps, 6, 10, -1).mean(axis=-1)
    summary = np.concatenate([f(halves, axis=-1) for f in (np.mean, np.std, np.min, np.max)], axis=-1)
    signal = np.concatenate([summary, bins.reshape(cells, steps, -1)], axis=-1)
    k = np.arange(1, steps + 1)[None, :, None]
    total = signal.cumsum(axis=1, dtype=float)
    recent = total.copy()
    recent[:, 5:] -= total[:, :-5]
    drift = recent / np.minimum(k, 5) - signal[:, :1]
    return np.concatenate([summary, total / k, drift], axis=-1).astype(np.float32)


def tree_predictions(train, life, lengths, query, seed):
    """Pool observed prefixes and fit forests on life and log life."""
    seen = np.arange(train.shape[1]) < lengths[:, None]
    features = _features(train)[seen]
    labels = np.repeat(life, lengths)
    test = _features(query).reshape(len(query) * query.shape[1], -1)
    forest = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=8,
                                 max_features=0.25, random_state=seed, n_jobs=2)
    mean = forest.fit(features, labels).predict(test)
    forest.fit(features, np.log(labels))
    trees = np.stack([tree.predict(test) for tree in forest.estimators_])
    geometric = np.exp(trees.mean(axis=0))
    median = np.exp(np.median(trees, axis=0))
    # An inverse-life weighted median minimizes empirical absolute percentage error.
    values = np.exp(np.sort(trees, axis=0))
    mass = (1 / values).cumsum(axis=0)
    index = (mass < 0.5 * mass[-1]).sum(axis=0)
    weighted = values[index, np.arange(len(test))]
    return np.column_stack([mean, geometric, median, weighted]).reshape(
        *query.shape[:2], len(TREE_NAMES)
    )

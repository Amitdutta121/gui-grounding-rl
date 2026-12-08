"""Paired bootstrap confidence intervals."""

from collections.abc import Hashable, Sequence

import numpy as np


def bootstrap_means(
    values: Sequence[float],
    groups: Sequence[Hashable] | None = None,
    samples: int = 5000,
    seed: int = 0,
) -> np.ndarray:
    """Bootstrap distribution of the mean.

    With `groups`, whole groups are resampled, for example all tasks that share a screenshot.
    """
    values = np.asarray(values, dtype=float)
    labels = np.arange(len(values)) if groups is None else np.unique(groups, return_inverse=True)[1]
    totals = np.bincount(labels, weights=values)
    counts = np.bincount(labels)
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for i in range(samples):
        chosen = rng.integers(len(counts), size=len(counts))
        means[i] = totals[chosen].sum() / counts[chosen].sum()
    return means


def interval(means: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)

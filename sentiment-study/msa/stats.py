"""Significance test: a paired bootstrap that resamples whole videos.

Clips from one video share a speaker and a topic, so they are not independent. Drawing whole
videos keeps that in mind. Scores are averaged over seeds first, so the test asks:
"with other videos, would the average run of model A still beat the average run of model B?"
"""
import numpy as np


def paired_bootstrap(value_a, value_b, videos, samples=10000, seed=0):
    """value_a and value_b: one number per clip (e.g. absolute error). Returns mean(a - b), 95% interval, p."""
    diff = np.asarray(value_a, float) - np.asarray(value_b, float)
    _, group = np.unique(videos, return_inverse=True)
    n = group.max() + 1
    totals, counts = np.bincount(group, diff, n), np.bincount(group, minlength=n)
    pick = np.random.default_rng(seed).integers(0, n, (samples, n))
    boot = totals[pick].sum(1) / counts[pick].sum(1)
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    return {
        "difference": float(diff.mean()),
        "low": float(np.quantile(boot, 0.025)),
        "high": float(np.quantile(boot, 0.975)),
        "p": float(min(1.0, 2 * (tail + 1) / (samples + 1))),
    }


def holm(p_values):
    """Holm correction: testing several things raises the chance of a lucky hit, so p-values are raised."""
    p = np.asarray(p_values, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out.tolist()

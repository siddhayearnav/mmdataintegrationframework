"""Significance test: a paired bootstrap that resamples films.

Each draw recomputes the score of both models on the same films, averaged over the seeds.
"""
import numpy as np

from .metrics import THRESHOLD, counts, from_counts


def paired_bootstrap(probs_a, probs_b, label, metrics, samples=10000, seed=0, chunk=250):
    """probs: one films x genres array per seed. Returns, per metric, score(a) - score(b), its 95% interval and p."""
    n, k = np.shape(label)
    table = [[counts(p > THRESHOLD, label > 0.5).reshape(n, -1) for p in probs] for probs in (probs_a, probs_b)]

    def values(weight):
        side = [[from_counts((weight @ t).reshape(len(weight), k, 3).astype(float)) for t in model] for model in table]
        return {m: np.mean([s[m] for s in side[0]], 0) - np.mean([s[m] for s in side[1]], 0) for m in metrics}

    rng, parts = np.random.default_rng(seed), []
    for start in range(0, samples, chunk):
        size = min(chunk, samples - start)
        parts.append(values(rng.multinomial(n, np.full(n, 1 / n), size).astype(np.float32)))
    whole, out = values(np.ones((1, n), np.float32)), {}
    for m in metrics:
        boot = np.concatenate([p[m] for p in parts])
        tail = min((boot <= 0).sum(), (boot >= 0).sum())
        out[m] = {"difference": float(whole[m][0]), "low": float(np.quantile(boot, 0.025)),
                  "high": float(np.quantile(boot, 0.975)), "p": float(min(1.0, 2 * (tail + 1) / (samples + 1)))}
    return out


def holm(p_values):
    """Holm correction: testing several things raises the chance of a lucky hit, so p-values are raised."""
    p = np.asarray(p_values, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out.tolist()

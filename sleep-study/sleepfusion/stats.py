"""Significance test: a paired bootstrap that resamples whole PEOPLE.

Windows from one night are not independent, so whole people are drawn. Each draw recomputes the score
of both models on the same people, averaged over the seeds.
"""
import numpy as np

from .metrics import K, confusion, from_confusion


def per_person(probs, label, person):
    """seeds x people x 5 x 5 confusion tables."""
    names, group = np.unique(person, return_inverse=True)
    return np.array([[confusion(label[group == g], p.argmax(1)[group == g]) for g in range(len(names))] for p in probs])


def paired_bootstrap(probs_a, probs_b, label, person, metric, samples=10000, seed=0):
    """probs: one windows x stages array per seed. Returns score(a) - score(b), its 95% interval and p."""
    a, b = per_person(probs_a, label, person), per_person(probs_b, label, person)
    n = a.shape[1]
    pick = np.random.default_rng(seed).integers(0, n, (samples, n))
    weight = np.stack([(pick == g).sum(1) for g in range(n)], 1).astype(float)

    def value(table, w):
        flat = table.reshape(len(table), n, K * K).astype(float)
        return np.mean([from_confusion((w @ s).reshape(-1, K, K))[metric] for s in flat], 0)

    boot = value(a, weight) - value(b, weight)
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    whole = np.ones((1, n))
    return {"difference": float((value(a, whole) - value(b, whole))[0]), "low": float(np.quantile(boot, 0.025)),
            "high": float(np.quantile(boot, 0.975)), "p": float(min(1.0, 2 * (tail + 1) / (samples + 1)))}


def holm(p_values):
    """Holm correction: testing several things raises the chance of a lucky hit, so p-values are raised."""
    p = np.asarray(p_values, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out.tolist()

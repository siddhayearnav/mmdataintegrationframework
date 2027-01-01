"""Scores. tests/test_metrics.py checks each one against scikit-learn and SciPy."""
import numpy as np


def weighted_f1(truth, pred):
    """F1 of each class, averaged by how many clips the class really has."""
    total = 0.0
    for c in (False, True):
        tp = np.sum((pred == c) & (truth == c))
        denom = np.sum(pred == c) + np.sum(truth == c)
        total += (2 * tp / denom if denom else 0.0) * np.mean(truth == c)
    return float(total)


def score(pred, label):
    pred, label = np.asarray(pred, np.float64), np.asarray(label, np.float64)
    polar = label != 0  # main accuracy: clips labelled exactly 0 (neutral) are left out
    p, t = pred[polar] > 0, label[polar] > 0
    p0, t0 = pred >= 0, label >= 0  # second version: neutral counts as non-negative
    varies = pred.std() > 1e-8 and label.std() > 1e-8
    return {
        "mae": float(np.mean(np.abs(pred - label))),
        "corr": float(np.corrcoef(pred, label)[0, 1]) if varies else None,  # undefined for a constant answer
        "acc2": float(np.mean(p == t)),
        "f1": weighted_f1(t, p),
        "acc2_with_neutral": float(np.mean(p0 == t0)),
        "f1_with_neutral": weighted_f1(t0, p0),
        "clips": int(len(label)),
        "clips_without_neutral": int(polar.sum()),
    }

"""Scores for choosing any number of 23 genres. Checked against scikit-learn in the tests."""
import numpy as np

THRESHOLD = 0.5


def counts(chosen, label):
    """Per film and genre: hits, chosen, true. Adding these up over films is all that the F1 scores need."""
    chosen, label = np.asarray(chosen, bool), np.asarray(label, bool)
    return np.stack([chosen & label, chosen, label], -1).astype(np.float32)  # films x genres x 3


def from_counts(c):
    """c: ... x genres x 3 totals."""
    f1 = 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1e-12)
    total = c.sum(-2)
    return {"macro_f1": f1.mean(-1), "weighted_f1": (f1 * c[..., 2]).sum(-1) / np.maximum(total[..., 2], 1e-12),
            "micro_f1": 2 * total[..., 0] / np.maximum(total[..., 1] + total[..., 2], 1e-12), "f1": f1}


def score(prob, label):
    label = np.asarray(label) > 0.5
    c = counts(prob > THRESHOLD, label)
    s, each, p = from_counts(c.sum(0).astype(float)), c.sum(1), np.clip(prob, 1e-7, 1 - 1e-7)
    return {"macro_f1": float(s["macro_f1"]), "weighted_f1": float(s["weighted_f1"]), "micro_f1": float(s["micro_f1"]),
            "samples_f1": float((2 * each[:, 0] / np.maximum(each[:, 1] + each[:, 2], 1e-12)).mean()),
            "loss": float(-np.where(label, np.log(p), np.log(1 - p)).mean()),
            **{f"f1_{i}": float(v) for i, v in enumerate(s["f1"])}, "films": len(label)}

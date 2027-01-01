"""Scores for choosing one of five sleep stages. Checked against scikit-learn in the tests."""
import numpy as np

K = 5


def confusion(truth, pred):
    """Rows: the true stage. Columns: the stage the model chose."""
    return np.bincount(K * np.asarray(truth, int) + np.asarray(pred, int), minlength=K * K).reshape(K, K)


def from_confusion(c):
    """Works on one table or on a stack of them (the last two axes are the table)."""
    c = np.asarray(c, float)
    hit, true, said = np.diagonal(c, axis1=-2, axis2=-1), c.sum(-1), c.sum(-2)
    total = c.sum((-2, -1))
    f1 = 2 * hit / np.maximum(true + said, 1e-12)
    accuracy = hit.sum(-1) / total
    chance = (true * said).sum(-1) / total**2
    return {"macro_f1": f1.mean(-1), "accuracy": accuracy, "kappa": (accuracy - chance) / np.maximum(1 - chance, 1e-12), "f1": f1}


def score(prob, label):
    label = np.asarray(label, int)
    s = from_confusion(confusion(label, prob.argmax(1)))
    return {"macro_f1": float(s["macro_f1"]), "accuracy": float(s["accuracy"]), "kappa": float(s["kappa"]),
            "loss": float(-np.log(np.clip(prob[np.arange(len(label)), label], 1e-12, 1)).mean()),
            **{f"f1_{i}": float(v) for i, v in enumerate(s["f1"])}, "windows": len(label)}

"""Predictions, including with modes removed or shuffled."""
import numpy as np
import torch

from .data import MODES

MISSING = {"+".join(ms): ms for ms in (("eeg",), ("eog",), ("emg",), ("eeg", "eog"), ("eeg", "emg"), ("eog", "emg"))}


@torch.no_grad()
def predict(model, split, removed=(), order=None, batch_size=512):
    """Chance of each stage per window. removed: modes taken from every window. order: whose signal each window gets."""
    model.eval()
    order = {m: torch.as_tensor(i) for m, i in (order or {}).items()}
    out = []
    for rows in torch.arange(len(split)).split(batch_size):
        x, mask = {}, {}
        for m in MODES:
            take = order[m][rows] if m in order else rows
            x[m], mask[m] = split.x[m][take], split.mask[m][take]
            if m in removed:
                mask[m] = torch.zeros_like(mask[m])
        out.append(torch.softmax(model(x, mask), 1))
    return torch.cat(out).float().numpy()


def removal_plan(n, cfg):
    """Which windows lose which modes. Every model gets the same plan, and a higher rate includes the lower one."""
    place = np.random.default_rng(cfg["mask_seed"]).permutation(n)
    return {f"missing:{name}:{rate:g}": (name, place < round(rate * n))
            for name in MISSING for rate in cfg["missing_rates"] if rate > 0}


def shuffle_plan(n, cfg):
    """Give every window the eye and/or muscle signal of a different window."""
    ring = np.random.default_rng(cfg["mask_seed"] + 1).permutation(n)
    order = np.empty(n, int)
    order[ring] = np.roll(ring, 1)
    return {f"shuffled:{'+'.join(ms)}": {m: order for m in ms} for ms in (("eog",), ("emg",), ("eog", "emg"))}


def base_conditions(model, split, cfg):
    """The ten passes that every table is made from."""
    preds = {"complete": predict(model, split)}
    preds.update({f"missing:{k}:1": predict(model, split, removed=ms) for k, ms in MISSING.items()})
    preds.update({k: predict(model, split, order=o) for k, o in shuffle_plan(len(split), cfg).items()})
    return preds


def expand(preds, cfg):
    """Fill in the 25/50/75% rates. Windows are predicted one by one, so a window that keeps its modes has its
    'complete' answer and a window that loses them has its '100% removed' answer. Nothing needs to be rerun."""
    out = dict(preds)
    for key, (name, gone) in removal_plan(len(preds["complete"]), cfg).items():
        out[key] = np.where(gone[:, None], preds[f"missing:{name}:1"], preds["complete"])
    return out


def average_predictions(single, present, prior):
    """Prediction averaging: the mean of the single-mode answers whose mode is available."""
    count = sum(present[m].astype(float) for m in MODES)
    total = sum(single[m] * present[m][:, None] for m in MODES)
    return np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], np.asarray(prior)[None])

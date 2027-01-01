"""Get predictions, including with modes removed or shuffled."""
import numpy as np
import torch

from .data import MODES

MISSING = {
    "text": ("text",), "audio": ("audio",), "video": ("video",),
    "text+audio": ("text", "audio"), "text+video": ("text", "video"), "audio+video": ("audio", "video"),
}


@torch.no_grad()
def predict(model, split, removed=None, order=None, batch_size=512):
    """removed: {mode: True where the clip loses it}. order: {mode: which clip's data each clip gets}."""
    model.eval()
    x, mask = dict(split.x), dict(split.mask)
    for m, index in (order or {}).items():
        index = torch.as_tensor(index, device=split.label.device)
        x[m], mask[m] = x[m][index], mask[m][index]
    for m, gone in (removed or {}).items():
        gone = torch.as_tensor(gone, device=split.label.device)
        mask[m] = mask[m] & ~gone.view(-1, 1)
    out = [model({m: x[m][i:i + batch_size] for m in MODES}, {m: mask[m][i:i + batch_size] for m in MODES})
           for i in range(0, len(split), batch_size)]
    return torch.cat(out).float().cpu().numpy()


def removal_plan(n, cfg):
    """Which clips lose which modes. Every model gets this same plan.

    Each clip has a fixed place in a random queue. A rate of 25% takes the first quarter,
    50% takes the first half, so a higher rate always includes the clips of a lower one.
    """
    place = np.random.default_rng(cfg["mask_seed"]).permutation(n)
    plan = {"complete": {}}
    for name, modes in MISSING.items():
        for rate in cfg["missing_rates"]:
            if rate > 0:
                plan[f"missing:{name}:{rate:g}"] = {m: place < round(rate * n) for m in modes}
    return plan


def shuffle_plan(n, cfg):
    """Give every clip the audio and/or video of a different clip."""
    ring = np.random.default_rng(cfg["mask_seed"] + 1).permutation(n)
    order = np.empty(n, int)
    order[ring] = np.roll(ring, 1)  # each clip takes from its neighbour in the ring, never from itself
    return {f"shuffled:{'+'.join(ms)}": {m: order for m in ms}
            for ms in (("audio",), ("video",), ("audio", "video"))}


def all_conditions(model, split, cfg):
    preds = {k: predict(model, split, removed=v) for k, v in removal_plan(len(split), cfg).items()}
    preds.update({k: predict(model, split, order=v) for k, v in shuffle_plan(len(split), cfg).items()})
    return preds


def available(split, removed):
    """True where a clip still has a mode: it had one to begin with and it was not removed."""
    return {m: split.mask[m].any(1).cpu().numpy() & ~np.asarray(removed.get(m, np.zeros(len(split), bool)))
            for m in MODES}


def average_predictions(single, present, prior):
    """Prediction averaging: the mean of the single-mode models whose mode is available."""
    total = sum(single[m] * present[m] for m in MODES)
    count = sum(present[m].astype(float) for m in MODES)
    return np.where(count > 0, total / np.maximum(count, 1), prior)

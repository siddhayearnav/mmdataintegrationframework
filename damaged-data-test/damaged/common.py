import json
import numpy as np
import torch

from damaged import SLEEP_STUDY  # also makes sleepfusion importable
from damaged.damage import MODES, SEEN, UNSEEN, damage, features

LOGS = str(SLEEP_STUDY / "runs")  # the trained models of the sleep study
raw = lambda split: (
    {m: torch.from_numpy(np.load(f"cache/{split}_{m}.npy", mmap_mode="c")) for m in MODES},
    np.load(f"cache/{split}_label.npy"),
    np.load(f"cache/{split}_person.npy"),
)


def stats():
    """Mean and spread from the undamaged training people, and each channel's typical size."""
    s = torch.load("cache/stats.pt")
    return s["stats"], s["sigma"]


def make_stats():
    x, _, _ = raw("train")
    st = {}
    for m in MODES:
        f = torch.cat([features(m, b) for b in x[m].split(1000)]).reshape(-1, features(m, x[m][:1]).shape[-1]).double()
        st[m] = (f.mean(0).float(), f.std(0, unbiased=False).float())
    torch.save(
        {"stats": st, "sigma": {m: torch.from_numpy(np.array(x[m])).std((0, 2)).view(1, -1, 1) for m in MODES}},
        "cache/stats.pt",
    )


def ready(x, st):
    return {m: ((features(m, x[m]) - st[m][0]) / st[m][1]).clamp(-10, 10) for m in MODES}


def full_mask(x):
    return {m: torch.ones(x[m].shape[:2], dtype=torch.bool) for m in MODES}


@torch.no_grad()
def run(model, f, gone=None, gate=False):
    """gone: {mode: windows whose signal is hidden}."""
    model.eval()
    P, G = [], []
    for i in range(0, len(f["eeg"]), 512):
        x = {m: f[m][i : i + 512] for m in MODES}
        k = full_mask(x)
        if gone is not None:
            k = {m: k[m] & ~gone[m][i : i + 512, None] for m in MODES}
        o = model(x, k, return_gate=True) if gate else model(x, k)
        if gate:
            o, g = o
            G.append(g)
        P.append(torch.softmax(o, 1))
    p = torch.cat(P).numpy()
    return (p, torch.cat(G).numpy()) if gate else p

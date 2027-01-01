"""Cut the training and validation nights into windows and keep the raw signals, so damage can be done to the signal itself."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import yaml
import pyedflib

from damaged import SLEEP_STUDY  # also makes sleepfusion importable
from sleepfusion.data import CHANNELS, WINDOW, read_stages, window_labels

cfg = yaml.safe_load(open(SLEEP_STUDY / "configs/sleep.yaml"))
P = json.load(open("people.json"))
raw = Path("raw")


def night(files):
    psg = next(f for f in files if "PSG" in f)
    hyp = next(f for f in files if "Hyp" in f)
    labels = window_labels(read_stages(raw / hyp), cfg["data"]["wake_margin_minutes"])
    sig = {}
    with pyedflib.EdfReader(str(raw / psg)) as f:
        names = f.getSignalLabels()
        for m, ch in CHANNELS.items():
            out = []
            for c in ch:
                i = names.index(c)
                r = int(f.getSampleFrequency(i))
                x = f.readSignal(i)
                n = len(x) // (r * WINDOW)
                out.append(x[: n * r * WINDOW].reshape(n, -1).astype(np.float32))
            sig[m] = np.stack(out, 1)
    keep = np.array(sorted(k for k in labels if k < min(len(v) for v in sig.values())))
    d = {m: v[keep] for m, v in sig.items()}
    d["label"] = np.array([labels[k] for k in keep], np.int64)
    return d


def job(a):
    split, p, k = a
    d = night(P["nights"][p][k])
    limit = {"train": 300, "valid": 400}.get(split)
    n = len(d["label"])
    if limit and n > limit:  # the same draw as in the original study
        pick = np.sort(np.random.default_rng([cfg["data"]["split_seed"], int(p)]).choice(n, limit, replace=False))
        d = {q: v[pick] for q, v in d.items()}
    d["person"] = np.array([p] * len(d["label"]))
    return split, d


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    jobs = []
    for p in sorted(P["where"]):
        s = P["where"][p]
        if s == "test":
            continue
        ks = sorted(P["nights"][p])
        jobs.append((s, p, ks[0]))
        if s == "valid" and len(ks) > 1:
            jobs.append(("night2", p, ks[1]))
    parts = {}
    with ProcessPoolExecutor(4) as ex:
        for s, d in ex.map(job, jobs):
            parts.setdefault(s, []).append(d)
    for s, ds in parts.items():
        for q in ds[0]:
            np.save(f"cache/{s}_{q}.npy", np.concatenate([d[q] for d in ds]))
        print(s, sum(len(d["label"]) for d in ds), [ds[0][m].shape for m in CHANNELS])
    from damaged.common import make_stats

    make_stats()  # averages and spreads of the undamaged training people

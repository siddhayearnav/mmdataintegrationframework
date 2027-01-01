# Is the failed shuffled-label check a leak or luck? Train on 8 different shuffles; look at EVERY epoch, no picking of the best.
import sys
import os
import time
import numpy as np
import torch
import yaml
import multiprocessing as mp

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R]
from sleepfusion.data import load, MODES
from sleepfusion.experiments import make_spec, default_hyper
from sleepfusion.evaluate import predict
from sleepfusion.metrics import score
from sleepfusion.models import build
from sleepfusion.train import hide_modes


def go(seed):
    torch.set_num_threads(1)
    cfg = yaml.safe_load(open(R + "/configs/sleep.yaml"))
    d = load(f"{R}/data/sleep_edf")
    tr, va = d["train"], d["valid"]
    y = tr.label[torch.as_tensor(np.random.default_rng(1000 + seed).permutation(len(tr)))]
    sh = np.bincount(y, minlength=5) / len(y)
    sp = make_spec("ours", seed, cfg, default_hyper(cfg))
    torch.manual_seed(seed)
    m, _ = build(sp, {k: tr.x[k].shape[-1] for k in MODES}, cfg, np.log(sh).tolist(), 5)
    o = torch.optim.AdamW(m.parameters(), lr=sp["lr"], weight_decay=sp["weight_decay"])
    out = []
    yv = va.label.numpy()
    b = -np.log(sh)[yv].mean()
    g = torch.Generator().manual_seed(seed)
    for e in range(8):
        m.train()
        t = time.time()
        for i in torch.randperm(len(tr), generator=g).split(128):
            l = torch.nn.functional.cross_entropy(
                m({k: tr.x[k][i] for k in MODES}, hide_modes({k: tr.mask[k][i] for k in MODES}, MODES, 0.3, g)), y[i]
            )
            o.zero_grad()
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()
        t = time.time() - t
        s = score(predict(m, va), yv)
        out.append((round(s["kappa"], 3), round(s["accuracy"], 3), round(s["loss"] / b, 3), round(t, 1)))
    return seed, out


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(4) as p:
        r = []
        for s, o in p.imap_unordered(go, range(8)):
            r.append(o)
            print(s, o, flush=True)
    k = np.array([[x[0] for x in o] for o in r])
    print(
        "kappa mean over shuffles per epoch",
        k.mean(0).round(3),
        "last epoch each",
        k[:, -1],
        "mean",
        k[:, -1].mean(),
        "se",
        k[:, -1].std(ddof=1) / 8**0.5,
    )

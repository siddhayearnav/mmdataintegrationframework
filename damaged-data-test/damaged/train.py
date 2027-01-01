"""Train one model with damaged signals mixed in. Usage: python -m damaged.train name seed [max_epochs]"""

import os
import sys
import time
import platform

from damaged.common import *
from damaged.soft_mask_model import SoftMaskModel, SentimentModel, count_parameters
from damaged.damage_conditions import scene
from sleepfusion.train import hide_modes, write_json, save_torch
from sklearn.metrics import f1_score
import torch.nn.functional as F

DIMS = {"eeg": 120, "eog": 60, "emg": 2}
SET = {
    "concat": dict(lr=1e-3, dropout=0.1, wd=1e-4),
    "attention": dict(lr=3e-4, dropout=0.1, wd=1e-4),
}  # tuned in the original study
KINDS = {
    "concat_hurt": ("concat", False, 0),
    "ours_hurt": ("attention", False, 0),
    "ours_soft": ("attention", True, 1.0),
    "concat_soft": ("concat", True, 1.0),
    "ours_soft_unguided": ("attention", True, 0),
    "ours_hurt_no_gate": ("attention", False, 0),
}  # added after the main result, to see whether the gate matters


def make(s):
    new = lambda w: (SoftMaskModel if s["soft"] else SentimentModel)(
        DIMS, MODES, s["fusion"], w, 4, s["dropout"], s["prior"], outputs=5, use_gate=s.get("use_gate", True)
    )

    def size(w):
        with torch.device("meta"):
            return count_parameters(new(w))

    return new(
        min(range(4, 200, 4), key=lambda w: abs(size(w) - 260000))
    )  # same budget for all, so the trust part is paid for with width


def trust_target(clean, hurt):
    return {m: torch.exp(-(hurt[m] - clean[m]).abs().mean(-1)) for m in MODES}


def f1(model, f, y):
    return f1_score(y, run(model, f).argmax(1), average="macro")


def train(name, seed, max_epochs=60, root="runs", patience=8, limit=None):
    torch.set_num_threads(1)
    d = f"{root}/{name}-s{seed}"
    if os.path.exists(d + "/metrics.json"):
        return
    os.makedirs(d, exist_ok=True)
    fusion, soft, lam = KINDS[name]
    st, sg = stats()
    x, y, _ = raw("train")
    y = torch.from_numpy(y)
    n = limit or len(y)
    share = np.bincount(y, minlength=5) / len(y)
    s = dict(
        name=name,
        fusion=fusion,
        soft=soft,
        trust_loss=lam,
        seed=seed,
        prior=np.log(share).tolist(),
        **SET[fusion],
        **({"use_gate": False} if name.endswith("no_gate") else {}),
    )
    write_json(d + "/spec.json", s)
    write_json(
        d + "/environment.json",
        {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
    )
    vc, _, vy, _ = scene("valid")
    vh, _, _, _ = scene("valid", kinds=SEEN, seed=7)
    torch.manual_seed(seed)
    model = make(s)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["wd"])
    log, best, bad = [], -1, 0
    if os.path.exists(d + "/last.pt"):
        c = torch.load(d + "/last.pt")
        model.load_state_dict(c["m"])
        opt.load_state_dict(c["o"])
        log, best, bad = c["log"], c["best"], c["bad"]
    while len(log) < max_epochs and bad < patience:
        t0 = time.time()
        es = seed * 100003 + len(log)
        torch.manual_seed(es)
        g = torch.Generator().manual_seed(es)
        model.train()
        tot = tq = 0
        for idx in torch.randperm(len(y), generator=g)[:n].split(128):
            b = {m: x[m][idx] for m in MODES}
            clean = ready(b, st)
            h, _ = damage(b, sg, g, SEEN, p=0.5)
            h = ready(h, st)
            mask = hide_modes(full_mask(h), MODES, 0.3, g)
            loss = F.cross_entropy(model(h, mask), y[idx])
            tot += loss.item() * len(idx)
            if lam:
                t = trust_target(clean, h)
                q = (
                    sum(
                        (F.binary_cross_entropy_with_logits(model.logits[m], t[m], reduction="none") * mask[m]).sum()
                        / mask[m].sum().clamp(min=1)
                        for m in MODES
                    )
                    / 3
                )
                loss = loss + lam * q
                tq += q.item() * len(idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        a, b = f1(model, vc, vy), f1(model, vh, vy)
        sc = (a + b) / 2
        if not np.isfinite(tot):
            raise RuntimeError("loss is not a number")
        log.append(
            dict(
                epoch=len(log) + 1,
                train_loss=tot / n,
                trust_loss=tq / n,
                valid_clean=a,
                valid_damaged=b,
                seconds=time.time() - t0,
            )
        )
        if sc > best:
            best, bad = sc, 0
            save_torch(d + "/best.pt", {"model": model.state_dict(), "epoch": len(log)})
        else:
            bad += 1
        save_torch(d + "/last.pt", dict(m=model.state_dict(), o=opt.state_dict(), log=log, best=best, bad=bad))
        write_json(d + "/epochs.json", log)
    e = max(log, key=lambda r: r["valid_clean"] + r["valid_damaged"])
    write_json(
        d + "/metrics.json",
        dict(
            run=f"{name}-s{seed}",
            parameters=count_parameters(model),
            epochs=len(log),
            best=e,
            seconds=sum(r["seconds"] for r in log),
        ),
    )
    print(name, seed, {k: round(v, 3) for k, v in e.items()}, flush=True)


if __name__ == "__main__":
    train(
        sys.argv[1],
        int(sys.argv[2]),
        *(int(a) for a in sys.argv[3:4]),
        **({"root": sys.argv[4]} if len(sys.argv) > 4 else {}),
    )

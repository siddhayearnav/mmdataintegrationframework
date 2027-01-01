"""Train and compare film models. Usage: python -m damaged.film_train_and_measure train name seed | measure"""

import sys
import os
import json
import glob
import time

from damaged import FILM_STUDY  # also makes filmfusion importable

sys.dont_write_bytecode = True
import numpy as np
import torch
from filmfusion.models import build
from filmfusion.train import load_run, hide_modes, write_json, save_torch
from filmfusion.metrics import score

M = ("text", "image")
R = "film/ready/"
DIM = {"text": 768, "image": 384}
LOGS = str(FILM_STUDY / "runs")  # the trained models of the film study
CFG = {"model": {"target_params": 260000, "heads": 4}}


def part(s, name):
    x = {m: torch.from_numpy(np.load(f"{R}{s}_{name}_{m}.npy", mmap_mode="c")) for m in M}
    k = torch.from_numpy(np.load(f"{R}{s}_{name}_mask.npy"))
    return x, {"text": k, "image": torch.ones(len(k), 49, dtype=torch.bool)}


def label(s):
    return np.load(f"{R}{s}.npz")["label"]


def halves(n):
    p = np.random.default_rng(777).permutation(n)
    return np.sort(p[: n // 2]), np.sort(p[n // 2 :])


def who_is_hit(n, seed, p=1.0):
    g = torch.Generator().manual_seed(seed)
    return hits(n, g, p)


def hits(n, g, p):
    c = torch.rand(n, generator=g) < p
    both = torch.rand(n, generator=g) < 0.3
    first = torch.rand(n, generator=g) < 0.5
    return {"text": c & (both | first), "image": c & (both | ~first)}


def blend(clean, bad, hit, rows):
    x, k = {}, {}
    for m in M:
        h = hit[m]
        a, b = clean[0][m][rows].float(), clean[1][m][rows]
        if h.any():
            a[h], b[h] = bad[0][m][rows[h]].float(), bad[1][m][rows[h]]
        x[m], k[m] = a, b
    return x, k


@torch.no_grad()
def run(model, clean, bad=None, hit=None, rows=None, hide=False):
    model.eval()
    out = []
    for i in range(0, len(rows), 256):
        r = torch.as_tensor(rows[i : i + 256])
        h = {m: (hit[m][i : i + 256] if hit else torch.zeros(len(r), dtype=torch.bool)) for m in M}
        x, k = blend(clean, bad or clean, h, r)
        if hide:
            k = {m: k[m] & ~h[m].unsqueeze(1) for m in M}
        out.append(torch.sigmoid(model(x, k)))
    return torch.cat(out).numpy()


def train(name, seed, max_epochs=60, root="runs_film"):
    torch.set_num_threads(1)
    d = f"{root}/{name}-s{seed}"
    if os.path.exists(d + "/metrics.json"):
        return
    os.makedirs(d, exist_ok=True)
    clean, bad, y = part("train", "clean"), part("train", "trained"), torch.from_numpy(label("train"))
    vc, vb, vy = part("valid", "clean"), part("valid", "trained"), label("valid")
    A, _ = halves(len(vy))
    vh = who_is_hit(len(A), 7)
    share = np.clip(y.numpy().mean(0), 1e-6, 1 - 1e-6)
    s = dict(
        name=name,
        fusion="concat" if name.startswith("concat") else "attention",
        modes=list(M),
        dropout=0.1,
        lr=1e-3,
        wd=1e-4,
        seed=seed,
        prior=np.log(share / (1 - share)).tolist(),
    )
    write_json(d + "/spec.json", s)
    torch.manual_seed(seed)
    model, width = build(s, DIM, CFG, s["prior"], 23)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    log, best, wait = [], -1, 0
    if os.path.exists(d + "/last.pt"):
        c = torch.load(d + "/last.pt")
        model.load_state_dict(c["m"])
        opt.load_state_dict(c["o"])
        log, best, wait = c["log"], c["best"], c["wait"]
    while len(log) < max_epochs and wait < 8:
        t0 = time.time()
        es = seed * 100003 + len(log)
        torch.manual_seed(es)
        g = torch.Generator().manual_seed(es)
        model.train()
        tot = 0
        for r in torch.randperm(len(y), generator=g).split(128):
            x, k = blend(clean, bad, hits(len(r), g, 0.5), r)
            k = hide_modes(k, M, 0.3, g)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x, k), y[r])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(r)
        a, b = score(run(model, vc, rows=A), vy[A])["macro_f1"], score(run(model, vc, vb, vh, A), vy[A])["macro_f1"]
        log.append(
            dict(epoch=len(log) + 1, train_loss=tot / len(y), valid_clean=a, valid_damaged=b, seconds=time.time() - t0)
        )
        if (a + b) / 2 > best:
            best, wait = (a + b) / 2, 0
            save_torch(d + "/best.pt", {"model": model.state_dict(), "epoch": len(log)})
        else:
            wait += 1
        save_torch(d + "/last.pt", dict(m=model.state_dict(), o=opt.state_dict(), log=log, best=best, wait=wait))
        write_json(d + "/epochs.json", log)
    write_json(
        d + "/metrics.json",
        dict(
            run=f"{name}-s{seed}",
            width=width,
            epochs=len(log),
            best=max(log, key=lambda e: e["valid_clean"] + e["valid_damaged"]),
        ),
    )
    print(name, seed, max(log, key=lambda e: e["valid_clean"] + e["valid_damaged"]), flush=True)


def one(a):
    name, path = a
    torch.set_num_threads(1)
    if os.path.exists(path + "/spec.json"):
        s = json.load(open(path + "/spec.json"))
        model, _ = build(s, DIM, CFG, s["prior"], 23)
        model.load_state_dict(torch.load(path + "/best.pt")["model"])
    else:
        model = load_run(LOGS, os.path.basename(path), DIM, "cpu")[0]
    y = label("valid")
    _, B = halves(len(y))
    c = part("valid", "clean")
    n = len(B)
    one_ = lambda m: {q: torch.full((n,), q == m) for q in M}
    h = who_is_hit(n, 101)
    out = {"clean": run(model, c, rows=B)}
    if name.startswith("old"):
        out["all_dev_clean"] = run(model, c, rows=np.arange(len(y)))
    for cond, bad, hit in (
        ("mixed_new", "new", h),
        ("mixed_trained", "trained", h),
        ("severe_text", "severe", one_("text")),
        ("severe_image", "severe", one_("image")),
    ):
        b = part("valid", bad)
        out[cond] = run(model, c, b, hit, B)
        out[cond + "+hidden_by_hand"] = run(model, c, b, hit, B, hide=True)
    return name, os.path.basename(path), out


def measure():
    from multiprocessing import Pool

    y = label("valid")
    _, B = halves(len(y))
    L = y[B] > 0.5
    P = {}
    jobs = [
        (n, p)
        for n, g in (
            ("old_ours", f"{LOGS}/mm_imdb-ours-s[0-4]-*"),
            ("old_concat", f"{LOGS}/mm_imdb-concat-s[0-4]-*"),
            ("ours_hurt", "runs_film/ours_hurt-s*"),
            ("concat_hurt", "runs_film/concat_hurt-s*"),
        )
        for p in sorted(glob.glob(g))
    ]
    with Pool(4) as pool:
        for n, k, o in pool.imap(one, jobs):
            P.setdefault(n, {})[k] = o
            if "all_dev_clean" in o:
                print(
                    k,
                    "reproduced",
                    round(score(o["all_dev_clean"], y)["macro_f1"], 4),
                    "logged",
                    round(json.load(open(f"{LOGS}/{k}/metrics.json"))["valid"]["macro_f1"], 4),
                )
    conds = [c for c in next(iter(P["old_ours"].values())) if c != "all_dev_clean"]
    S = {n: {k: {c: score(o[c], y[B])["macro_f1"] for c in conds} for k, o in v.items()} for n, v in P.items()}
    json.dump(S, open("results/film_scores.json", "w"), indent=1)
    print("films compared", len(B))
    print("macro-F1".ljust(30), *[n.rjust(14) for n in S])
    for c in conds:
        print(
            c.ljust(30),
            *[
                f"{np.mean([v[c] for v in S[n].values()]):.3f}±{np.std([v[c] for v in S[n].values()]):.3f}".rjust(14)
                for n in S
            ],
        )
    draws = np.random.default_rng(0).multinomial(len(B), np.ones(len(B)) / len(B), 10000).astype(np.float32)

    def boot(n, c):
        t = 0
        pt = 0
        for o in P[n].values():
            q = o[c] > 0.5
            f = lambda w: (
                2
                * (w @ (q & L).astype(np.float32))
                / np.maximum(w @ q.astype(np.float32) + w @ L.astype(np.float32), 1e-9)
            )
            t = t + f(draws).mean(1) / len(P[n])
            pt += f(np.ones((1, len(B)), np.float32)).mean() / len(P[n])
        return pt, t

    def gap(a, b, c):
        (pa, ta), (pb, tb) = boot(a, c), boot(b, c)
        s = ta - tb
        return dict(
            gap=float(pa - pb),
            low=float(np.percentile(s, 2.5)),
            high=float(np.percentile(s, 97.5)),
            p=float(min(1, 2 * (min((s <= 0).sum(), (s >= 0).sum()) + 1) / 10001)),
        )

    G = {
        "planned vs published ours": gap("ours_hurt", "old_ours", "mixed_new"),
        "planned vs concat same training": gap("ours_hurt", "concat_hurt", "mixed_new"),
    }
    prev = 0
    for i, k in enumerate(sorted(G, key=lambda k: G[k]["p"])):
        prev = G[k]["p_holm"] = max(prev, min(1, G[k]["p"] * (2 - i)))
    G["clean vs published ours"] = gap("ours_hurt", "old_ours", "clean")
    for c in ("severe_text", "severe_image", "mixed_trained"):
        G[f"extra {c} vs published ours"] = gap("ours_hurt", "old_ours", c)
        G[f"extra {c} vs concat same training"] = gap("ours_hurt", "concat_hurt", c)
    json.dump(G, open("results/film_compare.json", "w"), indent=1)
    for k, v in G.items():
        print(k.ljust(42), {a: round(b, 4) for a, b in v.items()})


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure()
    else:
        train(
            sys.argv[2],
            int(sys.argv[3]),
            *(int(a) for a in sys.argv[4:5]),
            **({"root": sys.argv[5]} if len(sys.argv) > 5 else {}),
        )

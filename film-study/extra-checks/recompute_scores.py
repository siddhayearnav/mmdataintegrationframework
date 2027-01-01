# Independent recomputation of the film results from the raw saved predictions.
# Does not import the project's metrics, stats or report code.
# usage: recompute_scores.py RUNS_DIR DATA_DIR
import json
import sys
import numpy as np
from sklearn.metrics import f1_score

R = sys.argv[1].rstrip("/") + "/"
D = sys.argv[2].rstrip("/") + "/"
reg = json.load(open(R + "registry.json"))
lock = json.load(open(R + "final_test_lock.json"))["run_ids"]
T = np.load(D + "mm_imdb/test.npz")
ids = {s: set(np.load(D + f"mm_imdb/{s}.npz")["id"]) for s in ("train", "valid", "test")}
print(
    "films",
    {k: len(v) for k, v in ids.items()},
    "overlap",
    len(ids["test"] & (ids["train"] | ids["valid"])),
    len(ids["train"] & ids["valid"]),
)
order = {i: k for k, i in enumerate(T["id"])}
P = {}
y = None
for lev in ("1", "6"):
    for n, rs in reg[lev].items():
        P[n] = []
        for r in rs:
            assert r in lock, r
            f = np.load(R + r + "/test_conditions.npz")
            c = json.load(open(R + r + "/config.json"))
            assert c["spec"]["name"] == n and c["spec"]["seed"] in range(5)
            if len(sys.argv) < 4:
                assert (f["label"] == T["label"][[order[i] for i in f["id"]]]).all()
            if y is None:
                y = f["label"].astype(int)
                fid = f["id"]
            assert (f["id"] == fid).all()
            P[n].append({k: f[k] for k in f.files if k[:3] in ("com", "mis", "shu")})


def avg(a, b, k):
    ht = 0.0 if k == "missing:text:1" else 1.0
    hi = 0.0 if k == "missing:image:1" else 1.0
    return (a[k] * ht + b[k] * hi) / (ht + hi)


P["average"] = [{k: avg(a, b, k) for k in a} for a, b in zip(P["text"], P["image"])]
conds = [
    k for k in P["ours"][0] if k in ("complete", "missing:text:1", "missing:image:1", "shuffled:text", "shuffled:image")
]
hit = lambda p: (p >= 0.5).astype(int)
print("films tested", len(y))
print("model".ljust(26), "macro weighted micro samples | macro by seed")
for n, ps in P.items():
    S = {
        a: [f1_score(y, hit(p["complete"]), average=a, zero_division=0) for p in ps]
        for a in ("macro", "weighted", "micro", "samples")
    }
    print(
        n.ljust(26),
        "  ".join(f"{np.mean(v):.3f}±{np.std(v, ddof=1):.3f}" for v in S.values()),
        "|",
        np.round(S["macro"], 3),
    )
print("\nmacro-F1 by condition", conds)
for n, ps in P.items():
    print(
        n.ljust(26),
        [
            round(float(np.mean([f1_score(y, hit(p[k]), average="macro", zero_division=0) for p in ps])), 3)
            for k in conds
            if k in ps[0]
        ],
    )
print("\nown bootstrap over films (2000 draws, seed 99): ours minus rival")
sup = y.sum(0)
rng = np.random.default_rng(99)
n = len(y)
W = rng.multinomial(n, np.ones(n) / n, size=2000).astype(np.float32)


def boot(ps):
    ma = we = 0
    for p in ps:
        h = hit(p["complete"])
        tp = W @ (h * y).astype(np.float32)
        d = W @ (h + y).astype(np.float32)
        s = W @ y.astype(np.float32)
        f = 2 * tp / np.maximum(d, 1)
        ma = ma + f.mean(1) / len(ps)
        we = we + (f * s).sum(1) / s.sum(1) / len(ps)
    return ma, we


B = {k: boot(v) for k, v in P.items()}
for riv in P:
    if riv == "ours":
        continue
    print(
        riv.ljust(26),
        *(
            f"{m}: {np.mean([f1_score(y, hit(p['complete']), average=m, zero_division=0) for p in P['ours']]) - np.mean([f1_score(y, hit(p['complete']), average=m, zero_division=0) for p in P[riv]]):+.4f} [{np.quantile(d, 0.025):+.4f},{np.quantile(d, 0.975):+.4f}]"
            for m, d in zip(("macro", "weighted"), (B["ours"][j] - B[riv][j] for j in (0, 1)))
        ),
    )

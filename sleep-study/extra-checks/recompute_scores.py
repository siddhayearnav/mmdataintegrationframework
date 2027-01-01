# independent recomputation from the raw saved predictions; does not import the project's metrics, stats or report code
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, cohen_kappa_score

STUDY = Path(__file__).resolve().parents[1]
R = str(STUDY / "runs") + "/"
reg = json.load(open(R + "registry.json"))
lock = json.load(open(R + "final_test_lock.json"))["run_ids"]
T = np.load(str(STUDY / "data/sleep_edf/test.npz"))
V = set(np.load(str(STUDY / "data/sleep_edf/valid.npz"))["person"])
Tr = set(np.load(str(STUDY / "data/sleep_edf/train.npz"))["person"])
y = T["label"]
who = T["person"]
print("test windows", len(y), "people", len(set(who)), "overlap", set(who) & (V | Tr))
P = {}
for lev in ("1", "4", "6"):
    for n, ids in reg[lev].items():
        P[n] = []
        for r in ids:
            assert r in lock
            f = np.load(R + r + "/test_conditions.npz")
            assert (f["label"] == y).all() and (f["id"] == T["id"]).all()
            c = json.load(open(R + r + "/config.json"))
            assert c["spec"]["name"] == n and c["spec"]["seed"] in range(5) and c["config"]["train"]["patience"] == 8
            P[n].append(f["complete"])
P["average"] = [(a + b) / 2 if 0 else None for a, b in []]
has = T["emg_mask"].any(1)
w = np.stack([np.ones(len(y)), np.ones(len(y)), has], 1)
P["average"] = [
    (a * w[:, :1] + b * w[:, 1:2] + c * w[:, 2:]) / w.sum(1, keepdims=True)
    for a, b, c in zip(P["eeg"], P["eog"], P["emg"])
]
f = lambda p, i=slice(None): f1_score(y[i], p[i].argmax(1), average="macro", labels=range(5), zero_division=0)
S = {}
for n, ps in P.items():
    S[n] = [f(p) for p in ps]
    print(
        f"{n:28s} F1 {np.mean(S[n]):.3f} ± {np.std(S[n], ddof=1):.3f} acc {np.mean([accuracy_score(y, p.argmax(1)) for p in ps]):.3f} kappa {np.mean([cohen_kappa_score(y, p.argmax(1)) for p in ps]):.3f}",
        [round(x, 3) for x in S[n]],
    )
people = np.unique(who)
ix = [np.flatnonzero(who == p) for p in people]
for riv in ("eeg", "concat", "ours_no_attention", "ours_no_gate"):
    d = [np.mean([f(a, i) for a in P["ours"]]) - np.mean([f(b, i) for b in P[riv]]) for i in ix]
    rng = np.random.default_rng(99)
    bs = []
    for _ in range(300):
        i = np.concatenate([ix[k] for k in rng.integers(0, 20, 20)])
        bs.append(np.mean([f(a, i) for a in P["ours"]]) - np.mean([f(b, i) for b in P[riv]]))
    from scipy.stats import wilcoxon

    print(
        "ours -",
        riv,
        "people where ours is higher",
        sum(x > 0 for x in d),
        "/20; own bootstrap 95%",
        np.quantile(bs, [0.025, 0.975]).round(4),
        "wilcoxon over people p=%.4f" % wilcoxon(d).pvalue,
    )

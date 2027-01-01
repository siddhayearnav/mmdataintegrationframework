# Independent recomputation of the key numbers with scikit-learn, without timing_test.py's scoring code
# Usage: python recompute_scores.py GROUP   (new, new_drug or old; run timing_test.py first)
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
WORK, STUDY = HERE / "work", HERE.parent / "sleep-study"
g = sys.argv[1]
z = np.load(f"{WORK}/{g}.npz")
y = z["label"]
who = z["person"]
reg = json.load(open(f"{STUDY}/runs/registry.json"))["1"]
R = json.load(open(f"{WORK}/report_{g}.json"))
f = lambda p, i=slice(None): f1_score(y[i], p[i], average="macro", labels=range(5), zero_division=0)
P = {n: [dict(np.load(f"{WORK}/{g}/{r}.npz")) for r in reg[n]] for n in ("ours", "concat", "ours_no_attention")}
off0 = lambda p, i=slice(None): f(p["delay@0"], i)
off30 = lambda p, i=slice(None): (f(p["delay@30"], i) + f(p["delay@-30"], i)) / 2
V = {
    n: (
        np.mean([off0(p) for p in ps]),
        np.mean([off30(p) for p in ps]),
        np.mean([f(q) for p in ps for q in p["together"]]),
        np.mean([f(q) for p in ps for q in p["apart"]]),
    )
    for n, ps in P.items()
}
for n, v in V.items():
    print(
        n,
        np.round(v, 4),
        "max diff from report %.1e"
        % max(abs(a - R["score"][n][c]) for a, c in zip(v, ("off0", "off30", "together", "apart"))),
    )
ix = [np.flatnonzero(who == p) for p in np.unique(who)]
if g == "old":
    T = np.load(f"{STUDY}/data/sleep_edf/test.npz")
    k = {(a, b): i for i, (a, b) in enumerate(zip(who, z["window"]))}
    m = np.array([k.get(t, -1) for t in zip(T["person"], T["window"])])
    ok = m >= 0
    print("windows matched", ok.sum(), len(m))
    print(
        "same answers as the saved final test:",
        [
            float(
                (
                    np.load(f"{STUDY}/runs/{r}/test_conditions.npz")["complete"].argmax(1)[ok] == p["delay@0"][m[ok]]
                ).mean()
            )
            for n in P
            for r, p in zip(reg[n], P[n])
        ],
    )
from scipy.stats import wilcoxon

for r in ("concat", "ours_no_attention"):
    a = lambda s, i: np.mean([s(p, i) for p in P["ours"]]) - np.mean([s(p, i) for p in P[r]])
    d = np.array([a(off0, i) - a(off30, i) for i in ix])
    n0 = np.array([a(off0, i) for i in ix])
    print(
        "vs",
        r,
        "| ours higher in",
        (n0 > 0).sum(),
        "of",
        len(ix),
        "people | gap shrinks at 30 s in",
        (d > 0).sum(),
        "people, Wilcoxon p=%.4f" % wilcoxon(d).pvalue,
    )
    s = [
        np.mean([off0(p) for p in [P["ours"][k]]]) - off30(P["ours"][k]) - off0(P[r][k]) + off30(P[r][k])
        for k in range(5)
    ]
    print("   shrink by seed", np.round(s, 4))

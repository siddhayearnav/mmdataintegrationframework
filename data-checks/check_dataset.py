"""Checks sizes, labels, splits and broken values of MOSI or MOSEI.

Usage: python check_dataset.py DATA_FOLDER STANDARD_FOLDS.py
(the second file is standard_folds.py of the CMU Multimodal SDK, which lists the official split)
"""

import sys
import csv
import collections
import numpy as np

from safe_loader import load

D = sys.argv[1]
d = load(D)
lab = {(r["video_id"], r["clip_id"]): r for r in csv.DictReader(open(D + "/label.csv", encoding="utf-8-sig"))}
print(D, "label.csv rows", len(lab), collections.Counter(r["mode"] for r in lab.values()))
vids = {}
ids = {}
txt = {}
for s in d:
    x = d[s]
    print(
        "\n##",
        s,
        {k: (v.shape, str(v.dtype)) if hasattr(v, "shape") else (type(v).__name__, len(v)) for k, v in x.items()},
    )
    y = np.asarray(x["regression_labels"], float).ravel()
    I = [str(i) for i in x["id"]]
    ids[s] = set(I)
    vids[s] = {i.split("$_$")[0] for i in I}
    txt[s] = list(map(str, x["raw_text"]))
    print(
        "n",
        len(I),
        "uniq",
        len(ids[s]),
        "videos",
        len(vids[s]),
        "label",
        y.min(),
        y.max(),
        "mean %.4f sd %.4f" % (y.mean(), y.std()),
        "nan",
        np.isnan(y).sum(),
        "neg/0/pos",
        (y < 0).sum(),
        (y == 0).sum(),
        (y > 0).sum(),
    )
    mm = [
        i
        for i, k in enumerate(I)
        if (lambda r: r is None or abs(float(r["label"]) - y[i]) > 1e-3)(lab.get(tuple(k.split("$_$"))))
    ]
    nt = [
        i
        for i, k in enumerate(I)
        if tuple(k.split("$_$")) in lab
        and lab[tuple(k.split("$_$"))]["text"].strip().lower() != txt[s][i].strip().lower()
    ]
    md = sum(1 for k in I if tuple(k.split("$_$")) in lab and lab[tuple(k.split("$_$"))]["mode"] != s)
    print("label mismatch vs csv", len(mm), "text mismatch", len(nt), "split mismatch", md)
    for m in ("text", "audio", "vision"):
        a = np.asarray(x[m])
        fr = [0] * 6
        hi = 0
        lo = 0
        f = 0
        z = 0
        ninf = 0
        nan = 0
        azc = 0
        for i in range(0, len(a), 1024):
            b = a[i : i + 1024]
            ninf += np.isinf(b).sum()
            nan += np.isnan(b).sum()
            c = np.where(np.isfinite(b), b, 0)
            zr = (c == 0).all(-1)
            z += zr.sum()
            f += zr.size
            azc += zr.all(1).sum()
            hi = max(hi, c.max())
            lo = min(lo, c.min())
        print(
            m,
            a.shape,
            "inf",
            ninf,
            "nan",
            nan,
            "range %.3g..%.3g" % (lo, hi),
            "zero frames %.1f%%" % (100 * z / f),
            "clips all-zero",
            azc,
        )
    tb = x.get("text_bert")
    if tb is not None:
        L = np.asarray(tb)[:, 1].sum(1)
        print("tokens median", np.median(L), "at cap50", (L >= 50).sum())
k = list(d)
for i in range(3):
    for j in range(i):
        print(
            k[j],
            k[i],
            "shared clips",
            len(ids[k[i]] & ids[k[j]]),
            "shared videos",
            len(vids[k[i]] & vids[k[j]]),
            "shared identical text>5 words",
            len({t for t in txt[k[i]] if len(t.split()) > 5} & set(txt[k[j]])),
        )
tr = np.asarray(d["train"]["regression_labels"], float).ravel()
for s in ("valid",):
    y = np.asarray(d[s]["regression_labels"], float).ravel()
    print(
        "mean-baseline",
        s,
        "MAE %.4f (train mean) %.4f (train median)" % (abs(y - tr.mean()).mean(), abs(y - np.median(tr)).mean()),
        "acc non0 predicting pos %.4f" % ((y > 0).sum() / (y != 0).sum()),
    )
import ast

t = ast.parse(open(sys.argv[2]).read())
f = {a.targets[0].id: set(ast.literal_eval(a.value)) for a in t.body if isinstance(a, ast.Assign)}
for s in d:
    o = f[f"standard_{s}_fold"]
    print("official", s, len(o), "ours in it", len(vids[s] & o), "ours not in it", len(vids[s] - o))
rng = np.random.default_rng(0)
for i in rng.choice(len(d["train"]["id"]), 10, replace=False):
    r = lab.get(tuple(str(d["train"]["id"][i]).split("$_$")))
    print(d["train"]["id"][i], "|", float(tr[i]), "| csv", r and r["label"], "|", txt["train"][i][:110])

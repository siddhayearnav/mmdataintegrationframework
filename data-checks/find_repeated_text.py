"""Finds clips whose words appear in more than one split, and training videos outside the official list.

Usage: python find_repeated_text.py DATA_FOLDER STANDARD_FOLDS.py
"""

import sys
import re
import ast
import numpy as np


from safe_loader import load

d = load(sys.argv[1])
t = ast.parse(open(sys.argv[2]).read())
f = {a.targets[0].id: set(ast.literal_eval(a.value)) for a in t.body if isinstance(a, ast.Assign)}
tv = {i.split("$_$")[0] for i in d["train"]["id"]}
for v in tv - f["standard_train_fold"]:
    print("odd train video", v, [(k, v in f[k]) for k in f], sum(i.startswith(v + "$") for i in d["train"]["id"]))
m = {}
for s in d:
    for i, x in enumerate(d[s]["raw_text"]):
        k = re.sub(r"\W+", " ", str(x).lower()).strip()
        if len(k.split()) > 5:
            m.setdefault(k, []).append((s, i))
c = 0
for k, L in m.items():
    if len({s for s, _ in L}) > 1:
        c += 1
        g = [(s, d[s]["id"][i], round(float(d[s]["regression_labels"][i]), 2)) for s, i in L][:4]
        a = [(d[s]["audio"][i], d[s]["vision"][i]) for s, i in L]
        r = []
        for q in (0, 1):
            u, w = a[0][q].ravel(), a[-1][q].ravel()
            r.append(round(float(np.corrcoef(u, w)[0, 1]), 3) if u.std() and w.std() else None)
        print(k[:70], g, "audio/vis corr", r, "exact", np.array_equal(a[0][0], a[-1][0]))
print("cross-split identical normalised texts", c)

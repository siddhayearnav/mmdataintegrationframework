"""Finds re-uploaded videos: the same voice or face numbers, or the same run of 8 words, under another video ID.

Usage: python find_repeated_videos.py DATA_FOLDER
"""

import sys
import re
import collections
import numpy as np

from safe_loader import load

d = load(sys.argv[1])
for m in ("audio", "vision"):
    own = collections.defaultdict(set)
    for s in d:
        a = np.round(np.nan_to_num(np.asarray(d[s][m]), neginf=0), 4).astype("f4") + 0.0
        nz = (a != 0).sum(-1) >= min(4, a.shape[-1])
        for i, j in zip(*np.nonzero(nz)):
            own[hash(a[i, j].tobytes())].add((s, d[s]["id"][i].split("$_$")[0]))
    P = collections.Counter()
    for v in own.values():
        if 1 < len(v) < 6:
            L = sorted(v)
            for i in range(len(L)):
                for j in range(i):
                    if L[i][0] != L[j][0] and L[i][1] != L[j][1]:
                        P[(L[j], L[i])] += 1
    print(sys.argv[1], m, "cross-split video pairs sharing identical frames", len(P), P.most_common(12))
T = collections.defaultdict(set)
n = collections.Counter()
for s in d:
    for i, x in enumerate(d[s]["raw_text"]):
        w = re.sub(r"\W+", " ", str(x).lower()).split()
        v = (s, d[s]["id"][i].split("$_$")[0])
        n[v] += 1
        for k in range(len(w) - 7):
            T[tuple(w[k : k + 8])].add((v, i))
S = collections.defaultdict(set)
for g in T.values():
    if 1 < len(g) < 30:
        L = sorted(g)
        for a in L:
            for b in L:
                if a[0][0] < b[0][0]:
                    S[(a[0], b[0])].add((a[1], b[1]))
big = [(k, len({p[0] for p in v}), n[k[0]], len({p[1] for p in v}), n[k[1]]) for k, v in S.items()]
big.sort(key=lambda t: -min(t[1] / t[2], t[3] / t[4]))
print("video pairs across splits sharing any 8-word run", len(big), "; >=half of clips in either:")
for b in big:
    if max(b[1] / b[2], b[3] / b[4]) >= 0.5:
        print(b)

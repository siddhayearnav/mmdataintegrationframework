"""The four planned comparisons: paired bootstrap over people, seeds averaged, Holm corrected."""

import glob
import json

import numpy as np

y, who = np.load("cache/night2_label.npy"), np.load("cache/night2_person.npy")
people = np.unique(who)


def table(name, cond):  # seeds x people x 5 x 5 confusion counts
    out = []
    for f in sorted(glob.glob(f"preds/{name}__*.npz")):
        p = np.load(f)[cond].argmax(1)
        out.append([np.bincount(5 * y[who == q] + p[who == q], minlength=25).reshape(5, 5) for q in people])
    return np.array(out)


def f1(c):
    tp = np.einsum("...ii->...i", c)
    return (2 * tp / np.maximum(c.sum(-1) + c.sum(-2), 1)).mean(-1)


draws = np.random.default_rng(0).multinomial(len(people), np.ones(len(people)) / len(people), 10000)


def gap(a, b, cond, cond_b=None):
    A, B = table(a, cond), table(b, cond_b or cond)
    d = f1(A.sum(1)).mean() - f1(B.sum(1)).mean()
    s = sum(f1(np.einsum("dp,pij->dij", draws, t)) for t in A) / len(A) - sum(
        f1(np.einsum("dp,pij->dij", draws, t)) for t in B
    ) / len(B)
    p = min(1, 2 * (min((s <= 0).sum(), (s >= 0).sum()) + 1) / (len(s) + 1))
    return dict(gap=d, low=np.percentile(s, 2.5), high=np.percentile(s, 97.5), p=p)


R = {
    f"soft mask vs {n}": gap("ours_soft", n, "mixed_new")
    for n in ("old_ours", "ours_hurt", "concat_hurt", "concat_soft")
}
prev = 0
for i, k in enumerate(sorted(R, key=lambda k: R[k]["p"])):
    prev = R[k]["p_holm"] = max(prev, min(1, R[k]["p"] * (4 - i)))
R["clean: soft mask vs old_ours"] = gap("ours_soft", "old_ours", "clean")
# not planned, for understanding only
for c in ("clean", "mixed_trained", "severe_eeg", "severe_eog", "severe_emg"):
    R[f"extra {c}: soft mask vs ours_hurt"] = gap("ours_soft", "ours_hurt", c)
for c in ("clean", "mixed_new"):
    R[f"extra {c}: ours_hurt vs old_ours"] = gap("ours_hurt", "old_ours", c)
    R[f"extra {c}: ours_hurt vs concat_hurt"] = gap("ours_hurt", "concat_hurt", c)
R["extra mixed_new: soft mask vs unguided"] = gap("ours_soft", "ours_soft_unguided", "mixed_new")
for c in ("clean", "mixed_new", "severe_eeg", "severe_eog"):
    R[f"extra {c}: ours_hurt vs ours_hurt_no_gate"] = gap("ours_hurt", "ours_hurt_no_gate", c)
for c in ("severe_eeg", "severe_eog", "severe_emg"):
    R[f"extra {c}: ours_hurt vs old_ours"] = gap("ours_hurt", "old_ours", c)
    R[f"extra {c}: ours_hurt vs concat_hurt"] = gap("ours_hurt", "concat_hurt", c)
R["extra mixed_new: ours_hurt vs old_concat"] = gap("ours_hurt", "old_concat", "mixed_new")
json.dump(R, open("results/sleep_compare.json", "w"), indent=1)
for k, v in R.items():
    print(
        k.ljust(48),
        f"{v['gap']:+.4f} ({v['low']:+.4f} to {v['high']:+.4f}) p={v['p']:.4f}",
        f"holm={v['p_holm']:.4f}" if "p_holm" in v else "",
    )

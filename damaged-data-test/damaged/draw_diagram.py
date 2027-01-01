"""The diagram. Numbers are read from the score files, never typed in."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

S = {
    **json.load(open("results/sleep_scores_published_models.json")),
    **json.load(open("results/sleep_scores_new_models.json")),
}
v = lambda n, c: np.mean([r[c] for r in S[n].values()])
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11})
INK, SOFT, LINE, NEW, NEWBG, BOX = "#1f2328", "#5b636d", "#8b949e", "#c2410c", "#fff1e6", "#f3f5f7"
fig = plt.figure(figsize=(13, 9.2), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 13)
ax.set_ylim(0, 9.2)
ax.axis("off")


def box(x, y, w, h, t, sub="", new=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.1",
            fc=NEWBG if new else BOX,
            ec=NEW if new else LINE,
            lw=2.2 if new else 1.1,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2 + (0.17 if sub else 0),
        t,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=NEW if new else INK,
    )
    if sub:
        ax.text(
            x + w / 2,
            y + h / 2 - (0.2 if "\n" not in sub else 0.28),
            sub,
            ha="center",
            va="center",
            fontsize=9.5,
            color=SOFT,
            linespacing=1.25,
        )


def arrow(a, b, c=LINE):
    ax.annotate(
        "", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.5, color=c, shrinkA=2, shrinkB=2, mutation_scale=13)
    )


ax.text(
    0.5,
    8.78,
    "Same model, new lesson: it now practises on damaged signals",
    fontsize=18,
    fontweight="bold",
    color=INK,
    va="center",
)
ax.text(
    0.5,
    8.38,
    "Orange is the only new part. It is used during training and switched off afterwards. Everything in grey is your current framework.",
    fontsize=11,
    color=SOFT,
    va="center",
)
ys = (7.0, 5.75, 4.5)
rng = np.random.default_rng(3)
for i, (y, m) in enumerate(zip(ys, ("Brain waves", "Eye movement", "Muscle"))):
    box(0.5, y, 1.75, 0.85, m)
    box(5.15, y, 1.6, 0.85, "Encoder", m.lower())
    arrow((2.25, y + 0.425), (2.75, y + 0.425))
    arrow((4.6, y + 0.425), (5.15, y + 0.425))
    arrow((6.75, y + 0.425), (7.35, y + 0.425))
    arrow((9.05, y + 0.425), (9.6, y + 0.425))
ax.add_patch(
    FancyBboxPatch((2.75, 4.35), 1.85, 3.65, boxstyle="round,pad=0,rounding_size=0.1", fc=NEWBG, ec=NEW, lw=2.2)
)
ax.text(3.675, 7.72, "Damage on purpose", ha="center", va="center", fontsize=11.5, fontweight="bold", color=NEW)
ax.text(3.675, 7.47, "half the training windows", ha="center", va="center", fontsize=9.5, color=SOFT)
t = np.linspace(0, 1, 160)
base = np.sin(t * 38) * 0.5 + np.sin(t * 61) * 0.3
for y, name, w, a in (
    (6.65, "noise", base + rng.normal(0, 0.75, 160), 0.15),
    (5.8, "loose sensor", np.where(t > 0.45, base * 0.06, base), 0.2),
    (4.8, "slow drift", base * 0.55 + 1.1 * np.sin(t * 7), 0.2),
):
    ax.plot(2.95 + 1.45 * t, y + 0.2 + a * w, color=NEW, lw=1)
    ax.text(3.675, y - 0.26, name, ha="center", va="center", fontsize=9.5, color=INK)
box(7.35, 4.35, 1.7, 3.65, "Attention", "signals look\nat each other")
box(9.6, 4.35, 1.5, 3.65, "Gate", "weighs each\nsignal")
box(11.55, 5.75, 1.05, 0.85, "Answer", "sleep stage")
arrow((11.1, 6.175), (11.55, 6.175))


def bars(x, title, sub, rows, lo=0, hi=0.8, w=5.4):
    ax.text(x, 3.62, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
    ax.text(x, 3.32, sub, fontsize=9.8, color=SOFT, va="center")
    for k, (n, a, new) in enumerate(rows):
        y = 2.72 - k * 0.5
        L = (w - 2.75) * a / hi
        ax.text(x + 2.05, y + 0.16, n, ha="right", va="center", fontsize=10.3, color=INK)
        ax.add_patch(Rectangle((x + 2.15, y), L, 0.32, fc=NEW if new else "#a9b1ba"))
        ax.text(
            x + 2.22 + L,
            y + 0.16,
            f"{a:.3f}",
            va="center",
            fontsize=10.5,
            fontweight="bold" if new else "normal",
            color=INK,
        )


ax.plot([0.5, 12.5], [4.0, 4.0], color="#d5dade", lw=1)
bars(
    0.5,
    "Brain waves badly damaged",
    "damage types the model never practised on",
    [
        ("current model", v("old_ours", "severe_eeg"), 0),
        ("with the new lesson", v("ours_hurt", "severe_eeg"), 1),
        ("joining, same lesson", v("concat_hurt", "severe_eeg"), 0),
        ("nothing damaged*", v("ours_hurt", "clean"), 0),
    ],
)
bars(
    6.9,
    "Every window has some damage",
    "damage types the model never practised on",
    [
        ("current model", v("old_ours", "mixed_new"), 0),
        ("with the new lesson", v("ours_hurt", "mixed_new"), 1),
        ("joining, same lesson", v("concat_hurt", "mixed_new"), 0),
        ("nothing damaged*", v("ours_hurt", "clean"), 0),
    ],
)
ax.text(
    0.5,
    0.62,
    "Bars show macro-F1 (higher is better), average of 5 training repeats, on a second night from the 13 validation people. Damage was added by us.",
    fontsize=9.5,
    color=SOFT,
    va="center",
)
ax.text(
    0.5,
    0.36,
    "* the model with the new lesson, on undamaged signals. This is a trial on validation people, not a final test result.",
    fontsize=9.5,
    color=SOFT,
    va="center",
)
fig.savefig("results/diagram.png", dpi=150)

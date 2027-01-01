"""Draws results/lead_by_delay.png from the three reports in results/. Usage: python draw_chart.py"""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results"
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
D = ["off0", "off6", "off14", "off30", "off60", "off300"]
X = range(6)
for ax, (g, t) in zip(
    axs,
    (
        ("new", "22 new people (main test)"),
        ("new_drug", "Same people, sleeping-pill night"),
        ("old", "Earlier 20 test people"),
    ),
):
    R = json.load(open(RESULTS / f"report_{g}.json"))["gap"]
    for r, c, m, l, o in (
        ("concat", "#D55E00", "o", "over simple joining", -0.06),
        ("ours_no_attention", "#0072B2", "s", "over itself without attention", 0.06),
    ):
        v = [R[r][d] for d in D]
        ax.errorbar(
            [x + o for x in X],
            [a["value"] for a in v],
            yerr=[[a["value"] - a["low"] for a in v], [a["high"] - a["value"] for a in v]],
            color=c,
            marker=m,
            ms=5,
            lw=1.6,
            elinewidth=1,
            capsize=2,
            label=l,
        )
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(t, fontsize=10)
    ax.set_xticks(list(X), ["0", "6", "14", "30", "60", "300"])
    ax.set_xlabel("Eye and muscle signals shifted by (s)", fontsize=9)
    ax.grid(alpha=0.25)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
axs[0].set_ylabel("Our model's lead (macro-F1)", fontsize=9)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(RESULTS / "lead_by_delay.png", dpi=180)

"""Draws the figures of the paper; build.js numbers them. Run: python figures.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8})

def box(ax, x, y, w, h, text, fill="white", bold=False, size=8):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec="black", lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", shrinkA=0, shrinkB=0, mutation_scale=7))

def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax

G, D = "#e8e8e8", "#cfcfcf"
# ---- fusion_types.png: where the modes meet ----
fig, ax = canvas(3.4, 2.75)
rows = [("Early fusion", 2.3), ("Intermediate fusion", 1.4), ("Late fusion", 0.5)]
for name, y in rows:
    ax.text(0.04, y + 0.38, name, fontsize=8, fontweight="bold", va="center")
    for i, m in enumerate(("Text", "Audio", "Video")):
        yy = y + 0.2 - 0.23 * i
        box(ax, 0.32, yy, 0.5, 0.18, m, size=7)
        if name == "Early fusion":
            arrow(ax, (0.57, yy), (1.0, y - 0.03 + (0.07 - 0.07 * i)))
        else:
            box(ax, 1.12, yy, 0.62, 0.18, "Encoder" if name[0] == "I" else "Model", size=7)
            arrow(ax, (0.57, yy), (0.81, yy))
            arrow(ax, (1.43, yy), (1.8, y - 0.03 + (0.07 - 0.07 * i)))
    y -= 0.03
    if name == "Early fusion":
        box(ax, 1.25, y, 0.5, 0.36, "Join\ninputs", D, size=7); box(ax, 2.1, y, 0.62, 0.36, "One\nmodel", size=7)
        arrow(ax, (1.5, y), (1.79, y)); arrow(ax, (2.41, y), (2.76, y))
    else:
        box(ax, 2.13, y, 0.66, 0.36, "Fuse\nfeatures" if name[0] == "I" else "Average\nscores", D, size=7)
        arrow(ax, (2.46, y), (2.76, y))
    box(ax, 3.05, y, 0.58, 0.22, "Output", G, size=7)
fig.savefig("fusion_types.png", dpi=400); plt.close(fig)

# ---- model_sentiment.png: the framework, and what fills each part in the case study ----
fig, ax = canvas(3.4, 4.3)
xs = (0.6, 1.7, 2.8)
for x, m, f in zip(xs, ("Text", "Audio", "Video"), ("768 per step", "5 per step", "20 per step")):
    box(ax, x, 4.07, 0.96, 0.34, f"{m} features\n{f}", G, size=7)
    box(ax, x, 3.42, 0.96, 0.4, f"{m} encoder\n(Transformer layer)", size=6.8)
    arrow(ax, (x, 3.9), (x, 3.62)); arrow(ax, (x, 3.22), (x, 2.93))
box(ax, 1.7, 2.7, 3.16, 0.46, "Cross-modal attention\neach modality looks at each of the others", D, size=7.5)
for x, m in zip(xs, ("text", "audio", "video")):
    arrow(ax, (x, 2.47), (x, 2.2)); box(ax, x, 2.02, 0.96, 0.36, f"Average over time\n({m})", size=7)
    arrow(ax, (x, 1.84), (x, 1.57))
box(ax, 1.7, 1.35, 3.16, 0.44, "Gate: one weight per modality, adding up to 1\n(a missing modality gets weight 0)", D, size=7.5)
arrow(ax, (1.7, 1.13), (1.7, 0.9))
box(ax, 1.7, 0.73, 2.0, 0.34, "Shared representation (weighted sum)", size=7)
arrow(ax, (1.7, 0.56), (1.7, 0.36))
box(ax, 1.7, 0.2, 2.0, 0.3, "Output layer: sentiment, −3 to +3", G, size=7)
ax.invert_yaxis()  # data flows upwards, as in framework.png
fig.savefig("model_sentiment.png", dpi=400); plt.close(fig)

# ---- framework.png: the general framework, drawn from the authors' own diagram; data flows upwards ----
BLUE, PALE = "#cfe0f4", "#eaf2fb"
fig, ax = canvas(3.4, 4.5)
def group(x, y, w, h, label, label_y):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc="none", ec="#555555", lw=0.8, ls=(0, (4, 3))))
    ax.text(x + 0.07, label_y, label, fontsize=7, fontweight="bold", va="center")
group(0.05, 0.05, 2.92, 1.97, "Modality-specific processing", 0.16)
xs = (0.56, 1.51, 2.46)
for x, m in zip(xs, "ABC"):
    box(ax, x, 0.45, 0.86, 0.32, f"Modality {m}\ndata", BLUE, size=7)
    box(ax, x, 1.06, 0.86, 0.44, "Pre-processing\nand features", PALE, size=7)
    box(ax, x, 1.69, 0.86, 0.34, f"Encoder {m}", PALE, size=7)
    arrow(ax, (x, 0.61), (x, 0.84)); arrow(ax, (x, 1.28), (x, 1.52)); arrow(ax, (x, 1.86), (x, 2.32))
group(0.05, 2.18, 2.92, 1.14, "Unified fusion module", 3.21)
box(ax, 1.51, 2.48, 2.76, 0.32, "Cross-modal attention (interactions)", D, size=7.5)
box(ax, 1.51, 2.96, 2.76, 0.28, "Average over steps, then gate (one weight each)", D, size=7.5)
for x in xs: arrow(ax, (x, 2.64), (x, 2.82))
arrow(ax, (1.51, 3.10), (1.51, 3.48))
box(ax, 1.51, 3.63, 1.9, 0.3, "Joint representation", "white", bold=True, size=7.5)
arrow(ax, (1.51, 3.78), (1.51, 4.02))
box(ax, 1.51, 4.23, 1.9, 0.42, "Learning and inference\nPrediction for the task", BLUE, size=7.5)
ax.plot([3.03, 3.11, 3.11, 3.03], [1.52, 1.52, 4.44, 4.44], color="black", lw=0.8)
ax.text(3.24, 2.95, "Trained together", rotation=90, fontsize=7.5, ha="center", va="center")
fig.savefig("framework.png", dpi=400); plt.close(fig)

# ---- model_sleep.png: the same framework as built for the sleep study ----
fig, ax = canvas(3.4, 4.3)
for x, m, f in zip((0.6, 1.7, 2.8), ("Brain waves", "Eye movement", "Muscle"), ("120 per step", "60 per step", "2 per step")):
    box(ax, x, 0.23, 0.96, 0.34, f"{m}\n{f}", G, size=7)
    box(ax, x, 0.88, 0.96, 0.4, f"{m.split()[0]} encoder\n(Transformer layer)", size=6.8)
    arrow(ax, (x, 0.4), (x, 0.68)); arrow(ax, (x, 1.08), (x, 1.37))
    arrow(ax, (x, 1.83), (x, 2.1)); box(ax, x, 2.28, 0.96, 0.36, f"Average over time\n({m.split()[0].lower()})", size=7)
    arrow(ax, (x, 2.46), (x, 2.73))
box(ax, 1.7, 1.6, 3.16, 0.46, "Cross-modal attention\neach modality looks at each of the others", D, size=7.5)
box(ax, 1.7, 2.95, 3.16, 0.44, "Gate: one weight per modality, adding up to 1\n(a missing modality gets weight 0)", D, size=7.5)
arrow(ax, (1.7, 3.17), (1.7, 3.4)); box(ax, 1.7, 3.57, 2.0, 0.34, "Shared representation (weighted sum)", size=7)
arrow(ax, (1.7, 3.74), (1.7, 3.94)); box(ax, 1.7, 4.1, 2.6, 0.3, "Output layer: Wake, N1, N2, N3 or REM", G, size=7)
fig.savefig("model_sleep.png", dpi=400); plt.close(fig)

# ---- model_film.png: the same framework as built for the film study, with two modalities ----
fig, ax = canvas(3.4, 4.3)
for x, m, f, n in zip((0.9, 2.5), ("Plot text (BERT)", "Poster image (ViT)"), ("768 per piece of plot", "384 per poster square"), ("Plot", "Poster")):
    box(ax, x, 0.23, 1.4, 0.34, f"{m}\n{f}", G, size=7)
    box(ax, x, 0.88, 1.4, 0.4, f"{n} encoder\n(Transformer layer)", size=6.8)
    arrow(ax, (x, 0.4), (x, 0.68)); arrow(ax, (x, 1.08), (x, 1.37))
    arrow(ax, (x, 1.83), (x, 2.1)); box(ax, x, 2.28, 1.4, 0.36, f"Average over steps\n({n.lower()})", size=7)
    arrow(ax, (x, 2.46), (x, 2.73))
box(ax, 1.7, 1.6, 3.16, 0.46, "Cross-modal attention\nplot looks at poster, poster looks at plot", D, size=7.5)
box(ax, 1.7, 2.95, 3.16, 0.44, "Gate: one weight per modality, adding up to 1\n(a missing modality gets weight 0)", D, size=7.5)
arrow(ax, (1.7, 3.17), (1.7, 3.4)); box(ax, 1.7, 3.57, 2.0, 0.34, "Shared representation (weighted sum)", size=7)
arrow(ax, (1.7, 3.74), (1.7, 3.94)); box(ax, 1.7, 4.1, 2.6, 0.3, "Output layer: yes or no for each of 23 genres", G, size=7)
fig.savefig("model_film.png", dpi=400); plt.close(fig)

# ---- missing_sentiment.png, missing_sleep.png and missing_film.png: test scores when modes are missing (values from collect_*.py) ----
import json
from pathlib import Path
STYLE = {"best": ("#555555", "o", "--"), "Prediction Averaging": ("#00b894", "D", "-"),
         "Concatenation": ("#f47230", "s", "-"), "Attention + Gate (Proposed)": ("#257de0", "^", "-")}


def missing_chart(source, best, words, guess, guess_label, ylabel, ylim, file, rows=3, height=4.3, legend=0.1):
    R = json.loads((Path(__file__).parent / source).read_text(encoding="utf-8"))
    fig, axes = plt.subplots(rows, 2, figsize=(3.4, height), sharex=True, sharey=True, squeeze=False)
    for ax, gone in zip(axes.flat, R["missing"][best]):
        ax.axhline(guess(R), color="#999999", lw=0.8, ls=":", label=guess_label)
        for name, (color, marker, line) in STYLE.items():
            name = best if name == "best" else name
            y = R["missing"][name][gone]
            ax.plot([100 * float(r) for r in y], list(y.values()), color=color, marker=marker, ls=line, lw=1.2, ms=3.6, mec="white", mew=0.4, label=name)
        ax.set_title("Without " + " and ".join(words[g] for g in gone.split("+")), fontsize=7.5)
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(*ylim); ax.tick_params(labelsize=7, length=2)
        ax.grid(axis="y", color="#e4e4e4", lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]: ax.set_ylabel(ylabel, fontsize=8)
    for ax in axes[-1]: ax.set_xlabel("Samples affected (%)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower center", ncol=2, fontsize=7, frameon=False, handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, legend, 1, 1), h_pad=0.6, w_pad=0.6)
    fig.savefig(file, dpi=300); plt.close(fig)


missing_chart("results_sentiment.json", "Text Only", {"T": "text", "A": "audio", "V": "video"}, lambda R: R["trivial"]["mae"],
              "Always the training average", "MAE", (0.9, 1.53), "missing_sentiment.png")
missing_chart("results_sleep.json", "Brain Waves Only", {"B": "brain waves", "E": "eye", "M": "muscle"}, lambda R: float(R["always_n2"]["f1"]),
              "Always N2", "Macro-F1", (0.05, 0.8), "missing_sleep.png")
missing_chart("results_film.json", "Plot Text Only", {"P": "plot", "I": "poster"}, lambda R: float(R["prior"]),
              "Nothing left to use", "Macro-F1", (0, 0.6), "missing_film.png", rows=1, height=2.02, legend=0.21)

# ================= figures that combine the three studies =================
# ---- framework_as_built.png: the framework as built for all three studies ----
fig, ax = canvas(3.4, 4.1)
STUDIES = [("Sentiment", ("Text\n768", "Audio\n5", "Video\n20")), ("Sleep", ("Brain waves\n120", "Eye\n60", "Muscle\n2")), ("Film", ("Plot\n768", "Poster\n384", None))]
XS = (1.0, 1.9, 2.8)
for (name, inputs), y in zip(STUDIES, (0.95, 0.58, 0.21)):
    ax.text(0.04, y, name, fontsize=7.5, fontweight="bold", va="center")
    for x, t in zip(XS, inputs):
        if t: box(ax, x, y, 0.84, 0.31, t, G, size=6.8)
ax.text(0.04, 1.2, "Input features per step", fontsize=6.8, va="center", style="italic")
for x, n in zip(XS, "123"):
    arrow(ax, (x, 1.11), (x, 1.32)); box(ax, x, 1.49, 0.84, 0.34, f"Encoder {n}\n(Transformer)", size=6.8)
    arrow(ax, (x, 1.66), (x, 1.82)); arrow(ax, (x, 2.16), (x, 2.32))
    box(ax, x, 2.46, 0.84, 0.28, "Average\nover steps", size=6.8); arrow(ax, (x, 2.60), (x, 2.76))
box(ax, 1.9, 1.99, 2.64, 0.34, "Cross-modal attention: each modality\nlooks at each of the others", D, size=7)
box(ax, 1.9, 2.93, 2.64, 0.34, "Gate: one weight per modality, adding up to 1\n(a missing modality gets weight 0)", D, size=7)
arrow(ax, (1.9, 3.10), (1.9, 3.25)); box(ax, 1.9, 3.38, 2.0, 0.26, "Shared representation (weighted sum)", size=7)
for x, t in zip((0.62, 1.72, 2.82), ("Sentiment:\none score", "Sleep:\none of 5 stages", "Film: yes or no\nfor 23 genres")):
    arrow(ax, (1.9 + (x - 1.72) * 0.6, 3.51), (x, 3.73)); box(ax, x, 3.90, 1.02, 0.34, t, G, size=6.8)
fig.savefig("framework_as_built.png", dpi=400); plt.close(fig)

# ---- missing_all.png: one row per study ----
ROWS = [("results_sentiment.json", "Text Only", (("T", "Sentiment: without text"), ("A+V", "Sentiment: without audio, video")), lambda R: R["trivial"]["mae"], "MAE", (0.9, 1.53)),
        ("results_sleep.json", "Brain Waves Only", (("B", "Sleep: without brain waves"), ("E+M", "Sleep: without eye, muscle")), lambda R: float(R["always_n2"]["f1"]), "Macro-F1", (0.05, 0.8)),
        ("results_film.json", "Plot Text Only", (("P", "Film: without plot"), ("I", "Film: without poster")), lambda R: float(R["prior"]), "Macro-F1", (0, 0.62))]
fig, axes = plt.subplots(3, 2, figsize=(3.4, 4.3), sharex=True, sharey="row")
for row, (source, best, panels, guess, ylabel, ylim) in zip(axes, ROWS):
    R = json.loads((Path(__file__).parent / source).read_text(encoding="utf-8"))
    for ax, (gone, title) in zip(row, panels):
        ax.axhline(guess(R), color="#999999", lw=0.8, ls=":", label="Simple guess")
        for name, (color, marker, line) in STYLE.items():
            y = R["missing"][best if name == "best" else name][gone]
            ax.plot([100 * float(r) for r in y], list(y.values()), color=color, marker=marker, ls=line, lw=1.2, ms=3.6, mec="white", mew=0.4, label="Best single modality" if name == "best" else name)
        ax.set_title(title, fontsize=7.2); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(*ylim); ax.tick_params(labelsize=7, length=2)
        ax.grid(axis="y", color="#e4e4e4", lw=0.5); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    row[0].set_ylabel(ylabel, fontsize=8)
for ax in axes[-1]: ax.set_xlabel("Samples affected (%)", fontsize=8)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles[1:] + handles[:1], labels[1:] + labels[:1], loc="lower center", ncol=2, fontsize=7, frameon=False, handlelength=2.4, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.6, w_pad=0.6)
fig.savefig("missing_all.png", dpi=300); plt.close(fig)

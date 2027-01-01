"""Build every table and chart from the saved logs. Anything not run yet shows as TBD."""
import csv
from pathlib import Path

import matplotlib
import numpy as np
from _common import load_config, parser

from sleepfusion.data import MODES, STAGES
from sleepfusion.evaluate import MISSING, average_predictions, expand, shuffle_plan
from sleepfusion.experiments import ABLATIONS, MAIN, MUST_HAVE, PAIRS, read
from sleepfusion.metrics import score
from sleepfusion.stats import holm, paired_bootstrap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

TITLE, UNIT, CLASS, GROUP, TOO_GOOD = "Sleep results", "window", "stage", "people", 0.90
NAMES = {"eeg": "Brain waves", "eog": "Eye movement", "emg": "Muscle activity"}
LABELS = {
    "eeg": "Brain waves only", "eog": "Eye movement only", "emg": "Muscle activity only", "average": "Prediction averaging",
    "concat": "Concat fusion", "ours": "Ours (attention + gate)", "ours_eeg_eog": "Ours, brain + eye", "ours_eeg_emg": "Ours, brain + muscle",
    "ours_eog_emg": "Ours, eye + muscle", "ours_no_attention": "Ours without attention", "ours_no_gate": "Ours without gate",
    "ours_no_modality_dropout": "Ours without modality dropout",
}
COLORS = {"eeg": "#0072B2", "eog": "#E69F00", "emg": "#009E73", "average": "#CC79A7", "concat": "#56B4E9", "ours": "#D55E00"}
MARKERS = {"eeg": "o", "eog": "s", "emg": "^", "average": "D", "concat": "v", "ours": "P"}
SCORES = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "kappa": "Cohen's kappa"}
SCORE_NOTE = "Macro-F1 is the main score: the F1 of the five stages, averaged. Higher is better for all three."
TESTED = ("macro_f1", "accuracy")
CLASSES = lambda report: STAGES


def floor(label, shares):
    """The simplest possible answer: always the most common training stage."""
    k = int(shares.argmax())
    return f"Always answer {STAGES[k]}", np.eye(5)[np.full(len(label), k)]


def class_count(label, i):
    return int((label == i).sum())


def compare(ours, other, saved, samples):
    return {m: paired_bootstrap(ours, other, saved["label"], saved["person"], m, samples) for m in TESTED}


MODELS = [*MAIN, *PAIRS, *ABLATIONS]
RATES_NOTE = "Every model loses the same ones. A model with nothing left to use answers with the training shares."
TBD = "TBD"


class Report:
    def __init__(self, runs, out, cfg):
        self.runs, self.out, self.cfg = runs, out, cfg
        out.mkdir(parents=True, exist_ok=True)
        registry = read(runs / "registry.json") or {}
        self.ids = {n: r for level in ("1", "4", "6") for n, r in registry.get(level, {}).items()}
        self.lines, self.trace, self.cache = [], [], {}

    # ---------- reading the logs ----------
    def metrics(self, name):
        return [read(self.runs / rid / "metrics.json") for rid in self.ids.get(name, [])]

    def conditions(self, name, split):
        """One dict of saved predictions per seed, or [] if this has not been run."""
        if (name, split) not in self.cache:
            if name == "average":
                got = self._average(split)
            else:
                files = [self.runs / rid / f"{split}_conditions.npz" for rid in self.ids.get(name, [])]
                got = [dict(np.load(f)) for f in files] if files and all(f.exists() for f in files) else []
            self.cache[name, split] = [expand(c, self.cfg) for c in got]
        return self.cache[name, split]

    def _average(self, split):
        singles = {m: self.conditions(m, split) for m in MODES}
        if not all(singles.values()):
            return []
        out = []
        for seed, group in enumerate(zip(*(singles[m] for m in MODES))):
            one, base = dict(zip(MODES, group)), group[0]
            prior, n = self.metrics(MODES[0])[seed]["train_shares"], len(base["label"])
            has = {m: base[f"has_{m}"] for m in MODES}
            result = {k: v for k, v in base.items() if k in ("label", "id", "person")}
            result["complete"] = average_predictions({m: one[m]["complete"] for m in MODES}, has, prior)
            for name, gone in MISSING.items():
                key = f"missing:{name}:1"
                result[key] = average_predictions({m: one[m][key] for m in MODES},
                                                  {m: has[m] & (m not in gone) for m in MODES}, prior)
            for key, order in shuffle_plan(n, self.cfg).items():
                result[key] = average_predictions({m: one[m][key] for m in MODES},
                                                  {m: has[m][order[m]] if m in order else has[m] for m in MODES}, prior)
            out.append(result)
        return out

    def run_ids(self, name):
        return sum((self.ids.get(m, []) for m in MODES), []) if name == "average" else self.ids.get(name, [])

    def values(self, name, split, key, metric):
        out = []
        for c in self.conditions(name, split):
            if ("score", key) not in c:
                c["score", key] = score(c[key], c["label"])
            out.append(c["score", key][metric])
        return out

    def cell(self, name, split, key, metric, table):
        values = self.values(name, split, key, metric)
        if not values:
            return TBD
        self.trace.append([table, LABELS[name], split, key, metric, " ".join(self.run_ids(name))])
        return self.fmt(values)

    @staticmethod
    def fmt(values):
        std = np.std(values, ddof=1) if len(values) > 1 else 0.0
        return f"{np.mean(values):.3f} ± {std:.3f}"

    # ---------- writing ----------
    def table(self, title, header, rows, note=""):
        self.lines += [f"\n## {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        if note:
            self.lines.append(f"\n{note}")
        with open(self.out / f"{title.lower().split(':')[0].replace(' ', '_')}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header, *rows])

    def figure(self, fig, name):
        if self.cfg.get("smoke"):
            fig.text(0.5, 0.5, "SMOKE TEST, NOT A RESULT", ha="center", va="center", fontsize=22, color="red", alpha=0.35, rotation=20)
        fig.savefig(self.out / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---------- the tables ----------
    def results(self, split, number, names, title, baseline=False):
        name = f"Table {number}"
        rows = [[LABELS[n]] + [self.cell(n, split, "complete", m, name) for m in SCORES] for n in names]
        if baseline and self.conditions(MODES[0], split):
            y = self.conditions(MODES[0], split)[0]["label"]
            text, prob = floor(y, np.array(self.metrics(MODES[0])[0]["train_shares"]))
            s = score(prob, y)
            rows.insert(0, [text] + [f"{s[m]:.3f}" for m in SCORES])
        self.table(f"{name}: {title}", ["Model", *SCORES.values()], rows, f"{split} split, mean ± standard deviation over 5 seeds. {SCORE_NOTE}")

    def per_class(self, split, number, names):
        rows = [[label] + [self.cell(n, split, "complete", f"f1_{i}", f"Table {number}") for n in names] for i, label in enumerate(CLASSES(self))]
        if self.conditions(names[0], split):
            y = self.conditions(names[0], split)[0]["label"]
            rows = [[f"{r[0]} ({class_count(y, i):,})", *r[1:]] for i, r in enumerate(rows)]
        self.table(f"Table {number}: F1 for each {CLASS}", [f"{CLASS.capitalize()} ({UNIT}s)", *[LABELS[n] for n in names]], rows, f"{split} split.")

    def gaps(self, number):
        rows = []
        for n in MODELS:
            m = self.metrics(n)
            if m:
                self.trace.append([f"Table {number}", LABELS[n], "all", "complete", "macro_f1", " ".join(self.ids[n])])
            notes = [x for r in m for x in r["diagnosis"]]
            test = self.values(n, "test", "complete", "macro_f1")
            rows.append([LABELS[n], self.fmt([r["train"]["macro_f1"] for r in m]) if m else TBD,
                         self.fmt([r["valid"]["macro_f1"] for r in m]) if m else TBD, self.fmt(test) if test else TBD,
                         "; ".join(f"{x} ({notes.count(x)} of {len(m)} runs)" for x in sorted(set(notes))) or TBD])
        self.table(f"Table {number}: Train, validation and test gap", ["Model", "Train macro-F1", "Validation macro-F1", "Test macro-F1", "Loss curves"],
                   rows, "All scores use the epoch with the best validation macro-F1.")

    def missing(self, split, number):
        rows, rates, names = [], [r for r in self.cfg["missing_rates"] if r > 0], [*MAIN, "average"]
        for what in MISSING:
            for n in names:
                rows.append([" and ".join(NAMES[m] for m in what.split("+")) + " removed", LABELS[n], self.cell(n, split, "complete", "macro_f1", f"Table {number}")]
                            + [self.cell(n, split, f"missing:{what}:{r:g}", "macro_f1", f"Table {number}") for r in rates])
        self.table(f"Table {number}: Macro-F1 with modes missing", ["Removed", "Model", "0%"] + [f"{r:.0%}" for r in rates], rows,
                   f"{split} split. The percentage is the share of {UNIT}s that lose the mode. {RATES_NOTE}")
        if not self.conditions("ours", split):
            return
        cols = min(3, len(MISSING))
        fig, axes = plt.subplots(-(-len(MISSING) // cols), cols, figsize=(3.7 * cols, 3.2 * -(-len(MISSING) // cols)), sharex=True, sharey=True, squeeze=False)
        for ax, what in zip(axes.flat, MISSING):
            for n in names:
                y = [np.mean(self.values(n, split, "complete" if r == 0 else f"missing:{what}:{r:g}", "macro_f1")) for r in self.cfg["missing_rates"]]
                ax.plot([100 * r for r in self.cfg["missing_rates"]], y, color=COLORS[n], marker=MARKERS[n], label=LABELS[n], lw=1.6, ms=5)
            ax.set_title("Without " + " and ".join(NAMES[m].lower() for m in what.split("+")), fontsize=10)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel(f"{UNIT.capitalize()}s missing it (%)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Macro-F1 (higher is better)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.02))
        self.figure(fig, f"missing_modes_{split}")

    def shuffled(self, split, number):
        keys = ["complete", *shuffle_plan(4, self.cfg)]
        rows = [[LABELS[n]] + [self.cell(n, split, k, "macro_f1", f"Table {number}") for k in keys] for n in ("concat", "average", "ours")]
        heads = [" and ".join(NAMES[m] for m in k.split(":")[1].split("+")) + " shuffled" for k in keys[1:]]
        self.table(f"Table {number}: Macro-F1 with signals shuffled between {UNIT}s", ["Model", "Correct", *heads], rows,
                   f"{split} split. If shuffling does not lower the score, the model is not using that mode.")

    def cost(self, number):
        cost, rows = read(self.runs / "cost.json"), []
        for n in MUST_HAVE:
            if not cost:
                rows.append([LABELS[n]] + [TBD] * 5)
                continue
            c = cost["models"][n]
            self.trace.append([f"Table {number}", LABELS[n], "valid", "complete", "cost", " ".join(c["train_run_ids"])])
            rows.append([LABELS[n], f"{c['parameters']:,}", f"{c['train_seconds_per_run']:.0f}", f"{c['seconds_per_epoch']:.1f}",
                         f"{c[f'inference_ms_one_{UNIT}']:.2f}", f"{c[f'inference_ms_per_{UNIT}_in_batch']:.3f}"])
        note = ("Measured on one CPU core. Training times come from runs that shared the machine with three others. "
                "They cover the fusion model only, not making the features. Peak GPU memory was not measured: there was no GPU.") if cost else ""
        self.table(f"Table {number}: Cost", ["Model", "Parameters", "Training s per run", "s per epoch", f"Inference ms, one {UNIT}", f"ms per {UNIT}, batch of 64"], rows, note)

    def significance(self, split, number):
        title, header = f"Table {number}: Is our model really better?", ["Ours against", "Measure", "Difference", "95% interval", "p", "p after Holm", "Verdict"]
        note = (f"{split} split. The opponents are the best single mode and the best simple fusion on validation, and our own model with attention "
                f"taken out. Scores are averaged over seeds and whole {GROUP} are resampled. A positive difference favours ours.")
        if not all(self.conditions(n, split) for n in ("ours", "average", "ours_no_attention")):
            return self.table(title, header, [[TBD] * 7], note)
        best = lambda names: max(names, key=lambda n: np.mean(self.values(n, "valid", "complete", "macro_f1")))
        tests, ours = [], self.conditions("ours", split)
        for rival in (best(MODES), best(("concat", "average")), "ours_no_attention"):
            got = compare([c["complete"] for c in ours], [c["complete"] for c in self.conditions(rival, split)], ours[0], self.cfg["bootstrap_samples"])
            tests += [(rival, m, got[m]) for m in TESTED]
            self.trace.append([f"Table {number}", f"{LABELS['ours']} vs {LABELS[rival]}", split, "complete", " ".join(TESTED), " ".join(self.run_ids("ours") + self.run_ids(rival))])
        rows = []
        for (rival, m, t), p in zip(tests, holm([t["p"] for *_, t in tests])):
            verdict = "no clear difference" if p >= 0.05 else ("ours is better" if t["difference"] > 0 else "OURS IS WORSE")
            rows.append([LABELS[rival], SCORES[m], f"{t['difference']:+.4f}", f"{t['low']:+.4f} to {t['high']:+.4f}", f"{t['p']:.4f}", f"{p:.4f}", verdict])
        self.table(title, header, rows, note)

    def curves(self):
        names = [n for n in MODELS if self.ids.get(n)]
        if not names:
            return
        cols = 4
        fig, axes = plt.subplots(-(-len(names) // cols), cols, figsize=(13, 2.9 * -(-len(names) // cols)), squeeze=False)
        for ax in axes.flat[len(names):]:
            ax.axis("off")
        for ax, n in zip(axes.flat, names):
            for i, rid in enumerate(self.ids[n]):
                e = read(self.runs / rid / "epochs.json")
                x = [r["epoch"] for r in e]
                for key, color, style, label in (("train_loss", "#999999", ":", "Train loss (dropout on)"), ("train_eval_loss", "#0072B2", "-", "Train loss (dropout off)"),
                                                 ("valid_loss", "#D55E00", "-", "Validation loss")):
                    ax.plot(x, [r[key] for r in e], color=color, lw=1, ls=style, label=label if i == 0 else None)
            ax.axhline(self.metrics(n)[0]["baseline_valid_loss"], color="black", lw=0.8, ls="--", label="Always give the training shares")
            ax.set_title(LABELS[n], fontsize=9)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel("Loss", fontsize=8)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.spines[["top", "right"]].set_visible(False)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        self.figure(fig, "loss_curves")

    def flags(self):
        found = []
        for n in self.ids:
            for split in ("valid", "test"):
                v = self.values(n, split, "complete", "macro_f1")
                if v and max(v) > TOO_GOOD:
                    found.append(f"{LABELS[n]} ({split}): macro-F1 {max(v):.3f} is suspiciously high")
                if len(v) > 1 and len({round(x, 6) for x in v}) < len(v):
                    found.append(f"{LABELS[n]} ({split}): two seeds gave identical results")
        repeat = read(self.runs / "repeat.json")
        self.lines += ["\n## Automatic warnings\n", *([f"- {f}" for f in found] or ["- None" if self.ids else "- TBD"])]
        self.lines.append(f"- Repeated seed: validation macro-F1 {repeat['first']:.4f}, then {repeat['second']:.4f} ({repeat['run_id']})"
                          if repeat else "- Repeated seed: TBD")

    def build(self):
        checks = read(self.runs / "checks.json")
        self.lines += [f"# {TITLE}", "", "Made by `scripts/report.py` from the logs. Do not edit by hand. `run_ids.csv` lists the runs behind every cell."]
        if self.cfg.get("smoke"):
            self.lines += ["", "**SMOKE TEST. A tiny sample and two epochs. These numbers mean nothing and must not be quoted.**"]
        self.lines += ["", "## Correctness checks", ""]
        self.lines += [f"- {'PASS' if c['passed'] else 'FAIL'}: {k}. {c['detail']}" for k, c in checks["checks"].items()] if checks else ["- TBD"]
        main = [*MODES, "average", "concat", "ours"]
        self.results("test", 1, main, "Main results on the test set", baseline=True)
        self.significance("test", 2)
        self.missing("test", 3)
        self.cost(4)
        if PAIRS:
            self.results("test", 5, [*MODES, *PAIRS, "ours"], "Two modes against three")
        self.shuffled("test", 6)
        self.results("test", 7, ["ours", *ABLATIONS], "Ablations")
        self.gaps(8)
        self.per_class("test", 9, main)
        self.lines.append("\n---\n\nValidation tables, for checking each step. Do not report these as final results.")
        self.results("valid", "V1", [*main, *PAIRS, *ABLATIONS], "All models on validation", baseline=True)
        self.missing("valid", "V2")
        self.shuffled("valid", "V3")
        self.curves()
        self.flags()
        (self.out / "results.md").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        with open(self.out / "run_ids.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["table", "row", "split", "condition", "measure", "run_ids"], *self.trace])
        print("Wrote", self.out / "results.md")


def main():
    p = parser(__doc__)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    cfg = load_config(args)
    runs = Path(args.runs)
    Report(runs, Path(args.out) if args.out else runs.with_name("report_smoke" if args.smoke else "report"), cfg).build()


if __name__ == "__main__":
    main()

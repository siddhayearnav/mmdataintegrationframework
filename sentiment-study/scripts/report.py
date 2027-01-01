"""Build every table and chart from the saved logs. Anything not run yet shows as TBD."""
import csv
from pathlib import Path

import matplotlib
import numpy as np
from _common import load_config, parser

from msa.data import MODES
from msa.evaluate import MISSING, average_predictions, removal_plan, shuffle_plan
from msa.experiments import ABLATIONS, MAIN, MUST_HAVE, PAIRS, read
from msa.metrics import score
from msa.stats import holm, paired_bootstrap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

LABELS = {
    "text": "Text only", "audio": "Audio only", "video": "Video only", "average": "Prediction averaging",
    "concat": "Concat fusion", "ours": "Ours (attention + gate)", "ours_text_audio": "Ours, text + audio",
    "ours_text_video": "Ours, text + video", "ours_audio_video": "Ours, audio + video",
    "ours_no_attention": "Ours without attention", "ours_no_gate": "Ours without gate",
    "ours_no_modality_dropout": "Ours without modality dropout",
}
COLORS = {"text": "#0072B2", "audio": "#E69F00", "video": "#009E73", "average": "#CC79A7", "concat": "#56B4E9", "ours": "#D55E00"}
MARKERS = {"text": "o", "audio": "s", "video": "^", "average": "D", "concat": "v", "ours": "P"}
TBD = "TBD"


class Report:
    def __init__(self, runs, out, cfg):
        self.runs, self.out, self.cfg = runs, out, cfg
        out.mkdir(parents=True, exist_ok=True)
        self.registry = read(runs / "registry.json") or {}
        self.ids = {n: r for level in ("1", "4", "6") for n, r in self.registry.get(level, {}).items()}
        self.lines, self.trace, self.cache = [], [], {}

    # ---------- reading the logs ----------
    def metrics(self, name):
        return [read(self.runs / rid / "metrics.json") for rid in self.ids.get(name, [])]

    def conditions(self, name, split):
        """One dict of saved predictions per seed, or [] if this has not been run."""
        if (name, split) not in self.cache:
            if name == "average":
                self.cache[name, split] = self._average(split)
            else:
                files = [self.runs / rid / f"{split}_conditions.npz" for rid in self.ids.get(name, [])]
                self.cache[name, split] = [dict(np.load(f)) for f in files] if files and all(f.exists() for f in files) else []
        return self.cache[name, split]

    def _average(self, split):
        singles = {m: self.conditions(m, split) for m in MODES}
        if not all(singles.values()):
            return []
        out = []
        for seed, group in enumerate(zip(*(singles[m] for m in MODES))):
            one = dict(zip(MODES, group))
            base, n = one["text"], len(one["text"]["label"])
            prior = self.metrics("text")[seed]["train_label_mean"]
            has = {m: base[f"has_{m}"] for m in MODES}
            result = {k: base[k] for k in ("label", "id", "source_video")}
            for key, removed in removal_plan(n, self.cfg).items():
                present = {m: has[m] & ~removed.get(m, np.zeros(n, bool)) for m in MODES}
                result[key] = average_predictions({m: one[m][key] for m in MODES}, present, prior)
            for key, order in shuffle_plan(n, self.cfg).items():
                present = {m: has[m][order[m]] if m in order else has[m] for m in MODES}
                result[key] = average_predictions({m: one[m][key] for m in MODES}, present, prior)
            out.append(result)
        return out

    def run_ids(self, name):
        return sum((self.ids.get(m, []) for m in MODES), []) if name == "average" else self.ids.get(name, [])

    def values(self, name, split, key, metric):
        return [score(c[key], c["label"])[metric] for c in self.conditions(name, split)]

    def cell(self, name, split, key, metric, table):
        values = self.values(name, split, key, metric)
        if not values:
            return TBD
        self.trace.append([table, LABELS[name], split, key, metric, " ".join(self.run_ids(name))])
        return self.fmt(values, percent=metric.startswith(("acc", "f1")))

    @staticmethod
    def fmt(values, percent=False):
        values = [v for v in values if v is not None]
        if not values:
            return "undefined"
        k, d = (100, 1) if percent else (1, 3)
        std = np.std(values, ddof=1) if len(values) > 1 else 0.0
        return f"{k * np.mean(values):.{d}f} ± {k * std:.{d}f}"

    # ---------- writing ----------
    def table(self, title, header, rows, note=""):
        self.lines += [f"\n## {title}\n", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
        if note:
            self.lines.append(f"\n{note}")
        slug = title.lower().split(":")[0].replace(" ", "_")
        with open(self.out / f"{slug}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([header, *rows])

    def figure(self, fig, name):
        if self.cfg.get("smoke"):
            fig.text(0.5, 0.5, "SMOKE TEST, NOT A RESULT", ha="center", va="center", fontsize=22, color="red", alpha=0.35, rotation=20)
        fig.savefig(self.out / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # ---------- the tables ----------
    def results(self, split, number, names, title):
        name = f"Table {number}"
        rows = [[LABELS[n]] + [self.cell(n, split, "complete", m, name)
                               for m in ("mae", "corr", "acc2", "f1", "acc2_with_neutral", "f1_with_neutral")] for n in names]
        self.table(f"{name}: {title}", ["Model", "MAE (lower is better)", "Correlation", "Accuracy %", "F1 %",
                                       "Accuracy % with neutral", "F1 % with neutral"], rows,
                   f"{split} split, mean ± standard deviation over seeds. Accuracy and F1 compare negative with positive "
                   "and leave out clips labelled 0; the last two columns count neutral as non-negative.")

    def gaps(self, number):
        rows = []
        for n in [*MAIN, *PAIRS, *ABLATIONS]:
            m = self.metrics(n)
            if m:
                self.trace.append([f"Table {number}", LABELS[n], "all", "complete", "mae", " ".join(self.ids[n])])
            notes = sorted({x for r in m for x in r["diagnosis"]})
            rows.append([LABELS[n], self.fmt([r["train"]["mae"] for r in m]) if m else TBD,
                         self.fmt([r["valid"]["mae"] for r in m]) if m else TBD,
                         self.fmt(self.values(n, "test", "complete", "mae") or [None]) if self.conditions(n, "test") else TBD,
                         "; ".join(notes) or TBD])
        self.table(f"Table {number}: Train, validation and test gap", ["Model", "Train MAE", "Validation MAE", "Test MAE", "Loss curves"], rows)

    def missing(self, split, number):
        rows = []
        rates = [r for r in self.cfg["missing_rates"] if r > 0]
        for what in MISSING:
            for n in [*MAIN, "average"]:
                rows.append([f"{what.replace('+', ' and ')} removed", LABELS[n], self.cell(n, split, "complete", "mae", f"Table {number}")]
                            + [self.cell(n, split, f"missing:{what}:{r:g}", "mae", f"Table {number}") for r in rates])
        self.table(f"Table {number}: MAE with modes missing", ["Removed", "Model", "0%"] + [f"{r:.0%}" for r in rates], rows,
                   f"{split} split. The percentage is the share of clips that lose the mode. Every model loses the same clips. "
                   "A model with nothing left to use answers with the training average.")
        if not self.conditions("ours", split):
            return
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
        for ax, what in zip(axes.flat, MISSING):
            for n in [*MAIN, "average"]:
                y = [np.mean(self.values(n, split, "complete" if r == 0 else f"missing:{what}:{r:g}", "mae")) for r in self.cfg["missing_rates"]]
                ax.plot([100 * r for r in self.cfg["missing_rates"]], y, color=COLORS[n], marker=MARKERS[n], label=LABELS[n], lw=1.6, ms=5)
            ax.set_title(f"Without {what.replace('+', ' and ')}", fontsize=10)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("Clips missing the mode (%)")
        for ax in axes[:, 0]:
            ax.set_ylabel("MAE (lower is better)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
        self.figure(fig, f"missing_modes_{split}")

    def shuffled(self, split, number):
        keys = ["complete", "shuffled:audio", "shuffled:video", "shuffled:audio+video"]
        rows = [[LABELS[n]] + [self.cell(n, split, k, "mae", f"Table {number}") for k in keys] for n in ("concat", "average", "ours")]
        self.table(f"Table {number}: MAE with audio and video shuffled between clips",
                   ["Model", "Correct", "Audio shuffled", "Video shuffled", "Both shuffled"], rows,
                   f"{split} split. If shuffling does not raise the error, the model is not using that mode.")

    def cost(self, number):
        cost = read(self.runs / "cost.json")
        rows = []
        for n in MUST_HAVE:
            c = (cost or {"models": {}})["models"].get(n)
            if not c:
                rows.append([LABELS[n]] + [TBD] * 6)
                continue
            mem = c["peak_train_memory_mb"]
            self.trace.append([f"Table {number}", LABELS[n], "valid", "complete", "cost", " ".join([c["run_id"], *c["train_run_ids"]])])
            rows.append([LABELS[n], f"{c['parameters']:,}", f"{c['train_seconds_per_run']:.1f}", f"{c['seconds_per_epoch']:.2f}",
                         f"{c['inference_ms_one_clip']:.2f}", f"{c['inference_ms_per_clip_in_batch']:.3f}",
                         f"{mem:.0f}" if mem else "TBD (needs a GPU)"])
        where = f"Inference measured on {cost['environment']['device']}; training on " \
                f"{', '.join(sorted({d for c in cost['models'].values() for d in c['train_devices']}))}. " if cost else ""
        self.table(f"Table {number}: Cost", ["Model", "Parameters", "Training s per run", "s per epoch", "Inference ms, one clip",
                                            "ms per clip, batch of 64", "Peak training memory MB"], rows,
                   where + "Times cover the fusion model only, not the feature extraction that came before it.")

    def significance(self, split, number):
        title = f"Table {number}: Is our model really better?"
        header = ["Ours against", "Measure", "Difference", "95% interval", "p", "p after Holm", "Verdict"]
        note = (f"{split} split. The opponents are the best single mode and the best simple fusion on validation, "
                "and our own model with attention taken out. "
                "Errors are averaged over seeds, then whole videos are resampled. MAE: negative favours ours. Accuracy: positive favours ours.")
        if not self.conditions("ours", split) or not self.conditions("average", split) or not self.conditions("ours_no_attention", split):
            return self.table(title, header, [[TBD] * 7], note)
        best = lambda names: min(names, key=lambda n: np.mean(self.values(n, "valid", "complete", "mae")))
        tests = []
        for rival in (best(MODES), best(("concat", "average")), "ours_no_attention"):
            ours, other = self.conditions("ours", split), self.conditions(rival, split)
            y, video = ours[0]["label"], ours[0]["source_video"]
            err = lambda group: np.mean([np.abs(c["complete"] - y) for c in group], 0)
            hit = lambda group: np.mean([(c["complete"] > 0) == (y > 0) for c in group], 0)
            n = self.cfg["bootstrap_samples"]
            tests.append((rival, "MAE", paired_bootstrap(err(ours), err(other), video, n)))
            k = y != 0
            tests.append((rival, "Accuracy", paired_bootstrap(hit(ours)[k], hit(other)[k], video[k], n)))
            self.trace.append([f"Table {number}", f"{LABELS['ours']} vs {LABELS[rival]}", split, "complete", "mae acc2",
                               " ".join(self.run_ids("ours") + self.run_ids(rival))])
        rows = []
        for (rival, what, t), p in zip(tests, holm([t["p"] for *_, t in tests])):
            better = t["difference"] < 0 if what == "MAE" else t["difference"] > 0
            verdict = "no clear difference" if p >= 0.05 else ("ours is better" if better else "OURS IS WORSE")
            rows.append([LABELS[rival], what, f"{t['difference']:+.4f}", f"{t['low']:+.4f} to {t['high']:+.4f}",
                         f"{t['p']:.4f}", f"{p:.4f}", verdict])
        self.table(title, header, rows, note)

    def curves(self):
        names = [n for n in [*MAIN, *PAIRS, *ABLATIONS] if self.ids.get(n)]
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
                ax.plot(x, [r["train_loss"] for r in e], color="#999999", lw=0.9, ls=":", label="Train loss (dropout on)" if i == 0 else None)
                ax.plot(x, [r["train_mae"] for r in e], color="#0072B2", lw=1, label="Train MAE" if i == 0 else None)
                ax.plot(x, [r["valid_mae"] for r in e], color="#D55E00", lw=1, label="Validation MAE and loss" if i == 0 else None)
            ax.axhline(self.metrics(n)[0]["baseline_valid_mae"], color="black", lw=0.8, ls="--", label="Always guess the average")
            ax.set_title(LABELS[n], fontsize=9)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel("MAE", fontsize=8)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.spines[["top", "right"]].set_visible(False)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        self.figure(fig, "loss_curves")

    def flags(self):
        found = []
        for n in self.ids:
            for split in ("valid", "test"):
                mae = self.values(n, split, "complete", "mae")
                if mae and min(mae) < 0.70:
                    found.append(f"{LABELS[n]} ({split}): MAE {min(mae):.3f} is far better than published work with these features")
                if len(mae) > 1 and len({round(v, 6) for v in mae}) < len(mae):
                    found.append(f"{LABELS[n]} ({split}): two seeds gave identical results")
        repeat = read(self.runs / "repeat.json")
        self.lines.append("\n## Automatic warnings\n")
        self.lines += [f"- {f}" for f in found] or ["- None" if self.ids else "- TBD"]
        self.lines.append(f"- Repeated seed: validation MAE {repeat['first']:.4f}, then {repeat['second']:.4f} ({repeat['run_id']})"
                          if repeat else "- Repeated seed: TBD")

    def build(self):
        checks = read(self.runs / "checks.json")
        self.lines += ["# Results", "", "Made by `scripts/report.py` from the logs. Do not edit by hand. "
                       "`run_ids.csv` lists the runs behind every cell."]
        if self.cfg.get("smoke"):
            self.lines += ["", "**SMOKE TEST. A tiny sample and two epochs. These numbers mean nothing and must not be quoted.**"]
        self.lines += ["", "## Correctness checks", ""]
        self.lines += [f"- {'PASS' if c['passed'] else 'FAIL'}: {k}. {c['detail']}" for k, c in checks["checks"].items()] if checks else ["- TBD"]
        main = ["text", "audio", "video", "average", "concat", "ours"]
        self.results("test", 1, main, "Main results on the test set")
        self.significance("test", 2)
        self.missing("test", 3)
        self.cost(4)
        self.results("test", 5, ["text", *PAIRS, "ours"], "Two modes against three")
        self.shuffled("test", 6)
        self.results("test", 7, ["ours", *ABLATIONS], "Ablations")
        self.gaps(8)
        self.lines.append("\n---\n\nValidation tables, for checking each step. Do not report these as final results.")
        self.results("valid", "V1", [*main, *PAIRS, *ABLATIONS], "All models on validation")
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
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    cfg = load_config(args)
    runs = Path(args.runs)
    out = Path(args.out) if args.out else runs.with_name("report_smoke" if args.smoke else "report")
    Report(runs, out, cfg).build()


if __name__ == "__main__":
    main()

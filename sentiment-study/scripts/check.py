"""Correctness checks. Every one must pass before any experiment may start."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from _common import load_config, load_data, parser, pick_device

from msa.data import MODES, SPLITS, read_arrays, read_label_file
from msa.evaluate import predict
from msa.experiments import default_hyper, make_spec, read
from msa.metrics import score
from msa.train import train_run, write_json


def check_leaks(arrays):
    """No clip or source video in two splits, including the same video re-uploaded under another ID."""
    problems = []
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        for key in ("id", "source_video"):
            shared = set(arrays[a][key]) & set(arrays[b][key])
            if shared:
                problems.append(f"{a} and {b} share {len(shared)} {key} values")
    for mode in ("audio", "video"):  # identical feature rows give away a re-upload
        seen = defaultdict(set)
        for s in SPLITS:
            rows, steps = np.nonzero(arrays[s][f"{mode}_mask"])
            for r, t in zip(rows, steps):
                row = np.round(arrays[s][mode][r, t], 4) + 0.0
                if (row != 0).sum() >= 4:
                    seen[row.tobytes()].add((s, str(arrays[s]["source_video"][r])))
        pairs = {tuple(sorted(v)) for v in seen.values() if len({s for s, _ in v}) > 1}
        problems += [f"same {mode} features in {p}" for p in sorted(pairs)]
    return not problems, "; ".join(problems) or "no shared clip, video or re-upload"


def check_labels(arrays, label_path, out):
    table, wrong = read_label_file(label_path), 0
    for s in SPLITS:
        for i, y, text in zip(arrays[s]["id"], arrays[s]["label"], arrays[s]["raw_text"]):
            row = table.get(str(i))
            wrong += row is None or abs(float(row["label"]) - y) > 1e-3 or row["mode"] != s \
                or row["text"].strip().lower() != str(text).strip().lower()
    train = arrays["train"]
    pick = np.random.default_rng(0).choice(len(train["id"]), 10, replace=False)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "label", "words", "video"])
        print("\n10 random training clips. Read each one: does the label fit the words?")
        for i in pick:
            line = [train["id"][i], round(float(train["label"][i]), 2), str(train["raw_text"][i]),
                    f"https://www.youtube.com/watch?v={train['source_video'][i]}"]
            w.writerow(line)
            print(f"  {line[1]:+.1f}  {line[2][:100]}")
    lo, hi = min(arrays[s]["label"].min() for s in SPLITS), max(arrays[s]["label"].max() for s in SPLITS)
    ok = wrong == 0 and lo >= -3 and hi <= 3
    return ok, f"{wrong} clips disagree with the label file; labels run from {lo:g} to {hi:g}"


def check_metrics():
    from scipy.stats import pearsonr
    from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
    rng = np.random.default_rng(0)
    y = np.round(rng.uniform(-3, 3, 200), 1)
    y[:20] = 0
    p = y + rng.normal(0, 1.5, 200)
    k, s = y != 0, score(p, y)
    trusted = {"mae": mean_absolute_error(y, p), "corr": pearsonr(p, y)[0],
               "acc2": accuracy_score(y[k] > 0, p[k] > 0), "f1": f1_score(y[k] > 0, p[k] > 0, average="weighted"),
               "acc2_with_neutral": accuracy_score(y >= 0, p >= 0),
               "f1_with_neutral": f1_score(y >= 0, p >= 0, average="weighted")}
    worst = max(abs(s[m] - v) for m, v in trusted.items())
    return worst < 1e-9, f"largest difference from scikit-learn and SciPy: {worst:.1e}"


def check_masks(model_run, runs, data, device):
    """Put garbage where a mode is masked. The answer must not move at all."""
    from msa.train import load_run
    valid = data["valid"]
    model, _ = load_run(runs, model_run, {m: valid.x[m].shape[-1] for m in MODES}, device)
    worst = 0.0
    for mode in MODES:
        gone = {mode: np.ones(len(valid), bool)}
        clean = predict(model, valid, removed=gone)
        dirty = valid.subset(range(len(valid)))
        dirty.x[mode] = torch.full_like(dirty.x[mode], 1e6)
        worst = max(worst, float(np.abs(predict(model, dirty, removed=gone) - clean).max()))
    return worst == 0.0, f"largest change in any prediction: {worst:g}"


def main():
    p = parser(__doc__)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg, device = load_config(args), pick_device()
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    results = {}

    def record(name, outcome):
        results[name] = {"passed": bool(outcome[0]), "detail": outcome[1]}
        print(f"\n[{'PASS' if outcome[0] else 'FAIL'}] {name}: {outcome[1]}")

    folder = Path(args.data) / cfg["dataset"]
    arrays = {s: read_arrays(folder, s, cfg["exclude_train_videos"] if s == "train" else ()) for s in SPLITS}
    record("No shared clips or videos", check_leaks(arrays))
    record("Labels match clips", check_labels(arrays, Path(args.data) / "raw" / cfg["source"]["label_file"],
                                              runs / "ten_examples.csv"))
    record("Metrics match a trusted library", check_metrics())

    # These checks train on the full data even in smoke mode: with a tiny sample they would prove nothing.
    full = {k: v for k, v in cfg.items() if k != "smoke"}
    full["train"] = {**cfg["train"], "max_epochs": 60, "patience": 8}
    data = load_data(args, full, device)
    baseline = score(np.full(len(data["valid"]), float(data["train"].label.mean())), data["valid"].label.cpu().numpy())
    record("Average-guess baseline", (True, f"validation MAE {baseline['mae']:.3f}, accuracy {baseline['acc2']:.1%}; "
                                            "a useful model must beat this"))
    check_runs = runs / "checks"
    hyper = default_hyper(full)

    twenty = data["train"].subset(np.random.default_rng(1).choice(len(data["train"]), 20, replace=False))
    memory_cfg = {**full, "train": {**full["train"], "max_epochs": 300, "patience": 300}}
    spec = make_spec("ours", 0, full, {**hyper, "dropout": 0.0, "weight_decay": 0.0}, modality_dropout=0.0, tag="memorise 20")
    rid = train_run(spec, memory_cfg, {"train": twenty, "valid": twenty}, check_runs, device)
    mae = read(check_runs / rid / "metrics.json")["train"]["mae"]
    record("Can memorise 20 clips", (mae < 0.1, f"MAE on those 20 clips: {mae:.3f} (must be under 0.1)"))
    record("Masked modes have no effect", check_masks(rid, check_runs, data, device))

    spec = make_spec("ours", 0, full, hyper, shuffle_labels=True, tag="shuffled labels")
    rid = train_run(spec, full, data, check_runs, device)
    m = read(check_runs / rid / "metrics.json")
    mae, base = m["valid"]["mae"], m["baseline_valid_mae"]
    record("Shuffled labels teach nothing", (mae > 0.97 * base, f"validation MAE {mae:.3f} against a baseline of {base:.3f}"))

    passed = all(r["passed"] for r in results.values())
    write_json(runs / "checks.json", {"passed": passed, "checks": results})
    print("\nAll checks passed." if passed else "\nSTOP: a check failed. Do not run experiments until it is explained.")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

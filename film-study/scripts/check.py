"""Correctness checks. Every one must pass before any experiment may start."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from _common import DEVICE, load_config, load_data, parser

from filmfusion.data import MODES, SPLITS, genre_names, load, normal
from filmfusion.evaluate import predict
from filmfusion.experiments import default_hyper, make_spec, read
from filmfusion.metrics import score
from filmfusion.train import load_run, train_run, write_json


def check_leaks(ids, films, vectors):
    problems, seen = [], {}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        shared = set(ids[a]) & set(ids[b])
        if shared:
            problems.append(f"{a} and {b} share {len(shared)} films")
    for s in SPLITS:
        for row, i in zip(vectors[s], ids[s]):
            for key in (("plot", normal(films[i]["plot"])), ("poster", np.round(row.astype(np.float32), 2).tobytes())):
                if key[0] == "plot" and len(key[1]) <= 40:
                    continue
                if seen.setdefault(key, s) != s:
                    problems.append(f"same {key[0]} in {seen[key]} and {s}: film {i}")
    return not problems, "; ".join(problems[:5]) or "no shared film, plot or poster"


def check_labels(data, ids, films, genres, official, out):
    """Compare every label with the original record, and the split with the authors' own list."""
    wrong = sum({g for g, y in zip(genres, row) if y > 0.5} != set(films[i]["genres"]) & set(genres)
                for s in SPLITS for i, row in zip(ids[s], data[s].label.numpy()))
    names = {"train": "train", "valid": "dev", "test": "test"}
    moved = sum(len(set(ids[s]) - {str(i) for i in official[names[s]]}) for s in SPLITS)
    pick = np.random.default_rng(0).choice(len(ids["train"]), 10, replace=False)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["film", "title", "genres", "plot"])
        print("\n10 random training films. Do the genres fit the plot?")
        for k in pick:
            film = films[ids["train"][k]]
            labels = [g for g, y in zip(genres, data["train"].label[k]) if y > 0.5]
            w.writerow([film["id"], film["title"], ", ".join(labels), film["plot"]])
            print(f"  {film['title']} [{', '.join(labels)}]: {film['plot'][:90]}")
    return wrong == 0 and moved == 0, f"{wrong} films disagree with the original records; {moved} films outside their official split"


def check_metrics():
    from sklearn.metrics import f1_score, log_loss
    rng = np.random.default_rng(0)
    y, p = rng.random((300, 23)) < 0.2, rng.random((300, 23))
    s, c = score(p, y), p > 0.5
    trusted = {f"{a}_f1": f1_score(y, c, average=a, zero_division=0) for a in ("macro", "weighted", "micro", "samples")}
    trusted["loss"] = np.mean([log_loss(y[:, g], p[:, g]) for g in range(23)])
    worst = max(abs(s[m] - v) for m, v in trusted.items())
    return worst < 1e-6, f"largest difference from scikit-learn: {worst:.1e}"


def check_masks(rid, runs, valid):
    """Put garbage where a mode is masked. The answer must not move at all."""
    model, _ = load_run(runs, rid, {m: valid.x[m].shape[-1] for m in MODES}, DEVICE)
    worst = 0.0
    for mode in MODES:
        dirty = valid.subset(range(len(valid)))
        dirty.x[mode] = torch.full_like(dirty.x[mode], 1e4)
        worst = max(worst, float(np.abs(predict(model, dirty, removed=(mode,)) - predict(model, valid, removed=(mode,))).max()))
    return worst == 0.0, f"largest change in any prediction: {worst:g}"


def main():
    args = parser(__doc__).parse_args()
    cfg, runs = load_config(args), Path(args.runs)
    folder, cache = Path(args.data) / cfg["dataset"], json.loads((Path(args.data) / "cache/films.json").read_text())
    runs.mkdir(parents=True, exist_ok=True)
    results = {}

    def record(name, outcome):
        results[name] = {"passed": bool(outcome[0]), "detail": outcome[1]}
        print(f"\n[{'PASS' if outcome[0] else 'FAIL'}] {name}: {outcome[1]}", flush=True)

    # The test file is opened here only to look for shared films and wrong labels. No model sees it.
    everything, films = load(folder, SPLITS, unlock_test=True), {f["id"]: f for f in cache["films"]}
    ids = {s: [str(i) for i in everything[s].id] for s in SPLITS}
    record("No shared films, plots or posters", check_leaks(ids, films, {s: everything[s].x["image"][:, 24].numpy() for s in SPLITS}))
    record("Labels and split match the original records",
           check_labels(everything, ids, films, genre_names(folder), cache["split"], runs / "ten_examples.csv"))
    del everything
    record("Metrics match a trusted library", check_metrics())

    full = {k: v for k, v in cfg.items() if k != "smoke"}  # full data even in smoke mode, or these would prove nothing
    full["train"] = {**cfg["train"], "max_epochs": 60, "patience": 8}
    data = load_data(args, full)
    y, share = data["valid"].label.numpy(), data["train"].label.numpy().mean(0)
    all_yes, usual = score(np.ones_like(y), y), score(np.tile(share, (len(y), 1)), y)
    record("Baseline to beat", (True, f"choosing every genre gives validation macro-F1 {all_yes['macro_f1']:.3f}; "
                                      f"always giving the usual genre shares gives {usual['macro_f1']:.3f} and loss {usual['loss']:.3f}"))
    check_runs, hyper = runs / "checks", default_hyper(full)
    twenty = data["train"].subset(np.random.default_rng(1).choice(len(data["train"]), 20, replace=False))
    memory = {**full, "train": {**full["train"], "max_epochs": 300, "patience": 300}}
    spec = make_spec("ours", 0, full, {**hyper, "dropout": 0.0, "weight_decay": 0.0}, modality_dropout=0.0, tag="memorise 20")
    rid = train_run(spec, memory, {"train": twenty, "valid": twenty}, check_runs, DEVICE)
    hit = read(check_runs / rid / "metrics.json")["train"]["micro_f1"]
    record("Can memorise 20 films", (hit == 1, f"micro-F1 on those 20 films: {hit:.3f} (must be 1)"))
    record("Masked modes have no effect", check_masks(rid, check_runs, data["valid"]))

    from sklearn.metrics import roc_auc_score
    fixed = {**full, "train": {**full["train"], "max_epochs": 8, "patience": 8}}
    spec = make_spec("ours", 0, fixed, hyper, shuffle_labels=True, tag="shuffled labels")
    rid = train_run(spec, fixed, data, check_runs, DEVICE, keep_last=True)
    m, epochs = read(check_runs / rid / "metrics.json"), read(check_runs / rid / "epochs.json")
    ratio = min(e["valid_loss"] for e in epochs) / m["baseline_valid_loss"]
    auc = roc_auc_score(y, np.load(check_runs / rid / "last_epoch_valid.npy"), average="macro")
    record("Scrambled labels teach nothing", (ratio > 0.97 and abs(auc - 0.5) < 0.02,
                                              f"best validation loss {ratio:.3f} times the baseline's; mean AUC {auc:.3f} (0.5 = chance)"))
    passed = all(r["passed"] for r in results.values())
    write_json(runs / "checks.json", {"passed": passed, "checks": results})
    print("\nAll checks passed." if passed else "\nSTOP: a check failed. Do not run experiments until it is explained.")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

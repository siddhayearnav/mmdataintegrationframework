"""Correctness checks. Every one must pass before any experiment may start."""
import copy
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from _common import DEVICE, load_config, load_data, parser
from run_level import train_all

from sleepfusion.data import MODES, SPLITS, STAGE_OF, STAGES, read_arrays
from sleepfusion.evaluate import predict
from sleepfusion.experiments import default_hyper, make_spec, read
from sleepfusion.metrics import score
from sleepfusion.train import load_run, train_run, write_json


def check_leaks(arrays, people):
    """No person in two splits, and no recording copied under another person's number."""
    problems, seen = [], defaultdict(set)
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        for key in ("person", "id"):
            shared = set(arrays[a][key]) & set(arrays[b][key])
            if shared:
                problems.append(f"{a} and {b} share {len(shared)} {key} values")
    for s in SPLITS:
        if {people[p]["split"] for p in set(arrays[s]["person"])} != {s}:
            problems.append(f"{s} holds a person who belongs elsewhere")
        for row, person in zip(arrays[s]["eeg"], arrays[s]["person"]):
            seen[np.round(row, 3).tobytes()].add(str(person))
    copies = {tuple(sorted(v)) for v in seen.values() if len(v) > 1}
    problems += [f"identical brain signal for people {c}" for c in sorted(copies)]
    return not problems, "; ".join(problems) or "no shared person, window or copied recording"


def raw_stage(path, window):
    """Read the stage of one window straight from the bytes of the label file, without the main reader."""
    for start, length, code in re.findall(rb"\+(\d+)\x15(\d+)\x14Sleep stage (.)\x14", path.read_bytes()):
        if int(start) <= window * 30 < int(start) + int(length):
            return STAGE_OF.get(code.decode())
    return None


def raw_signal(path, channel, window):
    """The same for the signal: decode one 30-second window by hand from the EDF layout."""
    with open(path, "rb") as f:
        head = f.read(256)
        n, per_record = int(head[252:256]), float(head[244:252])
        fields = {}
        for name, width in (("label", 16), ("sensor", 80), ("unit", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8),
                            ("filter", 80), ("samples", 8), ("reserved", 32)):
            fields[name] = [f.read(width).decode("latin1").strip() for _ in range(n)]
        i, samples = fields["label"].index(channel), [int(v) for v in fields["samples"]]
        rate = samples[i] / per_record
        record, offset = divmod(window * 30, per_record)
        f.seek(256 * (n + 1) + 2 * (int(record) * sum(samples) + sum(samples[:i]) + int(offset * rate)))
        x = np.frombuffer(f.read(2 * int(30 * rate)), "<i2").astype(float)
    pmin, pmax, dmin, dmax = (float(fields[k][i]) for k in ("pmin", "pmax", "dmin", "dmax"))
    return (x - dmin) * (pmax - pmin) / (dmax - dmin) + pmin


def check_labels(arrays, people, raw, out):
    wrong = total = 0
    for s in SPLITS:
        for person in np.unique(arrays[s]["person"]):
            hyp = next(raw.glob(people[person]["recording"][:6] + "*Hypnogram.edf"))
            mine = arrays[s]["person"] == person
            for k, y in list(zip(arrays[s]["window"][mine], arrays[s]["label"][mine]))[::10]:
                wrong, total = wrong + (raw_stage(hyp, int(k)) != y), total + 1
    train, worst = arrays["train"], 0.0
    pick = np.random.default_rng(0).choice(len(train["label"]), 10, replace=False)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["window", "stage", "slow brain waves % (0.5-4 Hz)", "eye signal spread (microvolts)", "chin muscle level"])
        print("\n10 random training windows")
        for i in pick:
            psg, k = raw / people[train["person"][i]]["recording"], int(train["window"][i])
            emg, eeg, eog = (raw_signal(psg, c, k) for c in ("EMG submental", "EEG Fpz-Cz", "EOG horizontal"))
            worst = max(worst, float(np.abs(emg - train["emg"][i].ravel()).max()))
            power = np.abs(np.fft.rfft((eeg - eeg.mean()).reshape(15, -1) * np.hanning(200), axis=1)) ** 2
            slow = power[:, 1:9].sum() / power[:, 1:61].sum()
            line = [train["id"][i], STAGES[train["label"][i]], f"{100 * slow:.0f}", f"{eog.std():.0f}", f"{emg.mean():.2f}"]
            w.writerow(line)
            print("  ", *line, sep="  ")
    ok = wrong == 0 and worst < 1e-3
    return ok, f"{wrong} of {total} labels and largest signal difference {worst:.1e} against a second, independent reader"


def check_metrics():
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, log_loss
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 300), rng.dirichlet(np.ones(5), 300)
    s, c = score(p, y), p.argmax(1)
    trusted = {"macro_f1": f1_score(y, c, average="macro"), "accuracy": accuracy_score(y, c),
               "kappa": cohen_kappa_score(y, c), "loss": log_loss(y, p),
               **{f"f1_{i}": v for i, v in enumerate(f1_score(y, c, average=None))}}
    worst = max(abs(s[m] - v) for m, v in trusted.items())
    return worst < 1e-9, f"largest difference from scikit-learn: {worst:.1e}"


def check_masks(rid, runs, valid):
    """Put garbage where a mode is masked. The answer must not move at all."""
    model, _ = load_run(runs, rid, {m: valid.x[m].shape[-1] for m in MODES}, DEVICE)
    worst = 0.0
    for mode in MODES:
        dirty = valid.subset(range(len(valid)))
        dirty.x[mode] = torch.full_like(dirty.x[mode], 1e6)
        worst = max(worst, float(np.abs(predict(model, dirty, removed=(mode,)) - predict(model, valid, removed=(mode,))).max()))
    return worst == 0.0, f"largest change in any prediction: {worst:g}"


def check_scrambled(args, cfg, hyper, folder):
    """Train on 24 different scrambles of the labels and score the LAST of 8 epochs each time.

    This replaced a check that failed: one scramble, scored at the luckiest of its 20 epochs, gave kappa 0.071 against
    a limit of 0.05. The first result is kept in first_check/. The authors approved this version before it was run.
    """
    fixed, whole = {**cfg, "train": {**cfg["train"], "max_epochs": 8, "patience": 8}}, copy.copy(args)
    whole.smoke = False
    ids = train_all([(make_spec("ours", s, fixed, hyper, shuffle_labels=True, tag="scrambled labels"), folder, False) for s in range(24)], whole, fixed)
    kappa = np.array([read(folder / rid / "epochs.json")[-1]["valid_kappa"] for rid in ids])
    mean, error = kappa.mean(), kappa.std(ddof=1) / len(kappa) ** 0.5
    return abs(mean) < 0.05 and abs(mean) <= 2 * error, (
        f"mean kappa over 24 scrambles {mean:+.3f}, standard error {error:.3f} (0 = chance; limits 0.05 and 2 standard errors); "
        f"single scrambles from {kappa.min():+.3f} to {kappa.max():+.3f}. An earlier version of this check failed, see first_check/")


def main():
    p = parser(__doc__)
    p.add_argument("--raw", default=None)
    args = p.parse_args()
    cfg, runs = load_config(args), Path(args.runs)
    raw, folder = Path(args.raw or Path(args.data) / "raw"), Path(args.data) / cfg["dataset"]
    runs.mkdir(parents=True, exist_ok=True)
    results = {}

    def record(name, outcome):
        results[name] = {"passed": bool(outcome[0]), "detail": outcome[1]}
        print(f"\n[{'PASS' if outcome[0] else 'FAIL'}] {name}: {outcome[1]}", flush=True)

    # The test file is opened here only to look for shared people and wrong labels. No model sees it.
    arrays, people = {s: read_arrays(folder, s) for s in SPLITS}, json.loads((folder / "people.json").read_text())
    record("No shared people or windows", check_leaks(arrays, people))
    record("Labels and signals match the recordings", check_labels(arrays, people, raw, runs / "ten_examples.csv"))
    record("Metrics match a trusted library", check_metrics())

    full = {k: v for k, v in cfg.items() if k != "smoke"}  # full data even in smoke mode, or these would prove nothing
    full["train"] = {**cfg["train"], "max_epochs": 60, "patience": 8}
    data = load_data(args, full)
    y = data["valid"].label.numpy()
    common = Counter(data["train"].label.tolist()).most_common(1)[0][0]
    guess = score(np.eye(5)[np.full(len(y), common)], y)
    record("Baseline to beat", (True, f"always answering {STAGES[common]} gives validation accuracy {guess['accuracy']:.1%}, "
                                      f"macro-F1 {guess['macro_f1']:.3f}"))
    check_runs, hyper = runs / "checks", default_hyper(full)
    twenty = data["train"].subset(np.random.default_rng(1).choice(len(data["train"]), 20, replace=False))
    memory = {**full, "train": {**full["train"], "max_epochs": 300, "patience": 300}}
    spec = make_spec("ours", 0, full, {**hyper, "dropout": 0.0, "weight_decay": 0.0}, modality_dropout=0.0, tag="memorise 20")
    rid = train_run(spec, memory, {"train": twenty, "valid": twenty}, check_runs, DEVICE)
    hit = read(check_runs / rid / "metrics.json")["train"]["accuracy"]
    record("Can memorise 20 windows", (hit == 1, f"{hit:.0%} of those 20 windows right (must be 100%)"))
    record("Masked modes have no effect", check_masks(rid, check_runs, data["valid"]))

    record("Scrambled labels teach nothing", check_scrambled(args, full, hyper, check_runs))
    passed = all(r["passed"] for r in results.values())
    write_json(runs / "checks.json", {"passed": passed, "checks": results})
    print("\nAll checks passed." if passed else "\nSTOP: a check failed. Do not run experiments until it is explained.")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

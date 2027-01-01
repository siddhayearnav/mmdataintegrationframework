"""Collect the verified numbers for the paper from the run logs. Writes results_sentiment.json (read by figures.py) and run_ids_sentiment.csv.

Run: python collect_sentiment.py <logs folder> <tables folder>
Every score is recomputed here from the saved predictions, without the project's own metric code, and must
agree with metrics.json, cost.json and the tables made by sentiment-study/scripts/report.py.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

LOGS, TABLES = Path(sys.argv[1]), Path(sys.argv[2])
HERE = Path(__file__).parent
NAMES = {
    "text": "Text Only", "audio": "Audio Only", "video": "Video Only", "concat": "Concatenation",
    "ours_no_attention": "Ours without Attention", "ours": "Attention + Gate (Proposed)",
    "ours_no_gate": "Ours without Gate", "ours_no_modality_dropout": "Ours without Modality Dropout",
    "ours_text_audio": "Ours, Text + Audio", "ours_text_video": "Ours, Text + Video", "ours_audio_video": "Ours, Audio + Video",
}


def read(*parts):
    return json.loads(LOGS.joinpath(*parts).read_text())


def mean_std(values):
    return f"{np.mean(values):.3f}\u00a0±\u00a0{np.std(values, ddof=1):.3f}"


def verified(run):
    m, epochs = read(run, "metrics.json"), read(run, "epochs.json")
    p = np.load(LOGS / run / "valid_predictions.npz")
    guess = p["prediction"] if "prediction" in p.files else p["complete"]
    best = min(epochs, key=lambda e: e["valid_mae"])
    assert np.isclose(np.abs(guess - p["label"]).mean(), m["valid"]["mae"], atol=1e-5), run
    assert np.isclose(best["valid_mae"], m["valid"]["mae"], atol=1e-5), run
    assert np.isclose(best["train_mae"], m["train"]["mae"], atol=1e-4), run
    return m


done, registry, cost = read("done.json"), read("registry.json"), read("cost.json")["models"]
out, trace = {"error": {}, "cost": {}}, []
for level in ("1", "4", "6"):
    if level not in done:
        continue
    for name, runs in registry[level].items():
        assert len(runs) == 5, name
        ms, label = [verified(r) for r in runs], NAMES[name]
        out["error"][label] = [mean_std([m[s]["mae"] for m in ms]) for s in ("train", "valid")]
        trace.append(["XI (training, validation)", label, " ".join(runs)])
        if level == "1":
            c = cost.get(name)
            seconds = np.mean([m["train_seconds"] for m in ms])
            assert not c or np.isclose(c["train_seconds_per_run"], seconds), name
            out["cost"][label] = [f"{ms[0]['parameters']:,}", f"{seconds:.1f}", f"{c['inference_ms_one_clip']:.2f}" if c else "TBD"]
            trace.append(["VIII", label, " ".join(runs)])
# ---------- the final test ----------
MODES = ("text", "audio", "video")
RUNS = {n: r for level in ("1", "4", "6") for n, r in registry[level].items()}
MAIN = ["text", "audio", "video", "average", "concat", "ours_no_attention", "ours"]
NAMES["average"] = "Prediction Averaging"
GONE = {"T": "text", "A": "audio", "V": "video", "T+A": "text+audio", "T+V": "text+video", "A+V": "audio+video"}
RATES = ["0.25", "0.5", "0.75", "1"]
TEST = {n: [dict(np.load(LOGS / r / "test_conditions.npz")) for r in runs] for n, runs in RUNS.items()}
Y, VIDEO = TEST["ours"][0]["label"], TEST["ours"][0]["source_video"]
assert len(Y) == 686 and all((c["id"] == TEST["ours"][0]["id"]).all() for cs in TEST.values() for c in cs)
CFG = read(RUNS["ours"][0], "config.json")["config"]
# Which clips lose or swap a mode: the same fixed plan as sentiment-study/msa/evaluate.py, from the logged seed.
place = np.random.default_rng(CFG["mask_seed"]).permutation(len(Y))
ring = np.random.default_rng(CFG["mask_seed"] + 1).permutation(len(Y))
donor = np.empty(len(Y), int)
donor[ring] = np.roll(ring, 1)
PLAN = {"complete": ("gone", {})}
for name in GONE.values():
    for r in RATES:
        PLAN[f"missing:{name}:{r}"] = ("gone", {m: place < round(float(r) * len(Y)) for m in name.split("+")})
for name in ("audio", "video", "audio+video"):
    PLAN[f"shuffled:{name}"] = ("swap", {m: donor for m in name.split("+")})


def average(seed, key):
    """Prediction averaging: the mean of the single-mode predictions whose mode is present."""
    kind, plan = PLAN[key]
    total, count = np.zeros(len(Y)), np.zeros(len(Y))
    for m in MODES:
        c = TEST[m][seed]
        has = c[f"has_{m}"]
        if m in plan:
            has = has[plan[m]] if kind == "swap" else has & ~plan[m]
        total, count = total + np.where(has, c[key], 0), count + has
    return np.where(count > 0, total / np.maximum(count, 1), read(RUNS["text"][seed], "metrics.json")["train_label_mean"])


def guesses(name, key="complete"):
    return [average(s, key) if name == "average" else c[key] for s, c in enumerate(TEST["text" if name == "average" else name])]


def mae(name, key="complete"):
    return [mean_absolute_error(Y, g) for g in guesses(name, key)]


def percent(values):
    return f"{100 * np.mean(values):.1f}\u00a0±\u00a0{100 * np.std(values, ddof=1):.1f}"


def scores(name):
    k, gs = Y != 0, guesses(name)
    sign = [((Y[k] > 0), (g[k] > 0)) for g in gs]
    return {"mae": mean_std(mae(name)), "corr": mean_std([pearsonr(g, Y)[0] for g in gs]),
            "acc": percent([accuracy_score(*s) for s in sign]), "f1": percent([f1_score(*s, average="weighted") for s in sign]),
            "acc_neutral": percent([accuracy_score(Y >= 0, g >= 0) for g in gs]),
            "f1_neutral": percent([f1_score(Y >= 0, g >= 0, average="weighted") for g in gs])}


def trace_test(table, names):
    for n in names:
        trace.append([table, NAMES[n], " ".join(sum((RUNS[m] for m in MODES), []) if n == "average" else RUNS[n])])


names = [*MAIN, *(n for n in RUNS if n not in MAIN)]
out["test"] = {NAMES[n]: scores(n) for n in names}
out["missing"] = {NAMES[n]: {g: {"0": np.mean(mae(n)), **{r: np.mean(mae(n, f"missing:{m}:{r}")) for r in RATES}} for g, m in GONE.items()} for n in MAIN}
out["missing_all"] = {NAMES[n]: [mean_std(mae(n, f"missing:{m}:1")) for m in GONE.values()] for n in MAIN}
out["shuffled"] = {NAMES[n]: [mean_std(mae(n, k)) for k in ("complete", "shuffled:audio", "shuffled:video", "shuffled:audio+video")] for n in ("concat", "average", "ours")}
out["trivial"] = {"mae": mean_absolute_error(Y, np.full(len(Y), read(RUNS["text"][0], "metrics.json")["train_label_mean"])), "acc_negative": float((Y[Y != 0] < 0).mean())}

# Paired bootstrap over whole videos, written separately from msa/stats.py and with another random seed.
valid = {n: np.mean([read(r, "metrics.json")["valid"]["mae"] for r in RUNS[n]]) for n in MODES}
assert min(valid, key=valid.get) == "text"
rivals, rows = ["text", "concat", "ours_no_attention"], []
rng, videos = np.random.default_rng(1), np.unique(VIDEO)
groups = [np.flatnonzero(VIDEO == v) for v in videos]
for rival in rivals:
    for what in ("MAE", "Accuracy"):
        f = (lambda g: np.abs(g - Y)) if what == "MAE" else (lambda g: ((g > 0) == (Y > 0)).astype(float))
        d = np.mean([f(g) for g in guesses("ours")], 0) - np.mean([f(g) for g in guesses(rival)], 0)
        keep = np.ones(len(Y), bool) if what == "MAE" else Y != 0
        t = np.array([d[g][keep[g]].sum() for g in groups])
        c = np.array([keep[g].sum() for g in groups])
        pick = rng.integers(0, len(groups), (10000, len(groups)))
        boot = t[pick].sum(1) / c[pick].sum(1)
        rows.append([rival, what, d[keep].mean(), *np.quantile(boot, [0.025, 0.975]), 2 * min((boot <= 0).mean(), (boot >= 0).mean())])


# ---------- must agree with the project's own tables ----------
def table(n):
    return list(csv.reader(open(TABLES / f"table_{n}.csv", encoding="utf-8")))[1:]


OWN = {"Text only": "text", "Audio only": "audio", "Video only": "video", "Prediction averaging": "average", "Concat fusion": "concat",
       "Ours (attention + gate)": "ours", "Ours without attention": "ours_no_attention", "Ours without gate": "ours_no_gate",
       "Ours without modality dropout": "ours_no_modality_dropout", "Ours, text + audio": "ours_text_audio",
       "Ours, text + video": "ours_text_video", "Ours, audio + video": "ours_audio_video"}
plain, compared = (lambda s: s.replace("\u00a0", " ")), 0
for number in (1, 5, 7):
    for label, *cells in table(number):
        assert cells == [plain(v) for v in out["test"][NAMES[OWN[label]]].values()], (number, label, cells)
        compared += len(cells)
for removed, label, *cells in table(3):
    m = removed.removesuffix(" removed").replace(" and ", "+")
    assert cells == [plain(mean_std(mae(OWN[label], k))) for k in ["complete", *(f"missing:{m}:{r}" for r in RATES)]], (removed, label)
    compared += len(cells)
for label, *cells in table(6):
    assert cells == [plain(v) for v in out["shuffled"][NAMES[OWN[label]]]], label
    compared += len(cells)
for label, train, val, test, _ in table(8):
    assert [train, val] == [plain(v) for v in out["error"][NAMES[OWN[label]]]] and test == plain(out["test"][NAMES[OWN[label]]]["mae"]), label
    compared += 3
for label, params, seconds, _, one, *_ in table(4):
    assert [params, seconds, one] == out["cost"][NAMES[OWN[label]]], label
    compared += 3
out["significance"] = []
for (label, what, diff, interval, p, holm, verdict), mine in zip(table(2), rows):
    assert OWN[label] == mine[0] and what == mine[1] and float(diff) == round(mine[2], 4), (label, what)
    low, high = map(float, interval.split(" to "))
    assert abs(low - mine[3]) < 0.004 and abs(high - mine[4]) < 0.004 and abs(float(p) - mine[5]) < 0.03, (label, what, mine)
    out["significance"].append([NAMES[OWN[label]], what, float(diff), low, high, float(p), float(holm), verdict])
    compared += 1
print(compared, "table cells recomputed and equal")

trace_test("VII, IX", MAIN)
trace_test("X", ["ours", *rivals])
trace_test("XI (test)", [n for n in names if n != "average"])
trace_test("XII", ["ours_text_audio", "ours_text_video", "ours_audio_video", "ours"])
trace_test("XIII", ["concat", "average", "ours"])
trace_test("Missing-modality figure", ["text", "average", "concat", "ours"])
size = read("size_check.json")
for n, runs in size["run_ids"].items():
    small = np.mean([read("size_check", r, "metrics.json")["valid"]["mae"] for r in runs])
    assert np.isclose(small, size["validation_mae"][n]["small"]) and np.isclose(np.mean([read(r, "metrics.json")["valid"]["mae"] for r in RUNS[n]]), size["validation_mae"][n]["normal"]), n
out["size_check"] = {NAMES[n]: v for n, v in size["validation_mae"].items()}
trace += [["Quarter-size check, Section VI-A", NAMES[n], " ".join(r)] for n, r in size["run_ids"].items()]

out["tuned"] = {NAMES[k]: f"{v['lr']} / {v['dropout']} / {v['weight_decay']}" for k, v in read("tuned.json").items()}
trace += [["Tuned settings, Section VI-A", NAMES[n], " ".join(r for r in registry["tune"] if r.startswith(f"mosi-{n}-s"))] for n in read("tuned.json")]
out["repeat"] = read("repeat.json")
trace.append(["Repeated seed, Section VI-A", NAMES["ours"], out["repeat"]["run_id"]])
out["versions"] = read(registry["1"]["ours"][0], "environment.json")
trace.append(["VI (versions)", "All models", registry["1"]["ours"][0]])
HERE.joinpath("results_sentiment.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
with open(HERE / "run_ids_sentiment.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["table", "row", "run_ids"], *trace])

"""Collect the verified sleep numbers for the paper. Writes results_sleep.json and run_ids_sleep.csv.

Run: python collect_sleep.py ../../sleep-study/results
Every test score is recomputed here from the saved predictions with scikit-learn, and must equal the tables made by
sleep-study/scripts/report.py. The bootstrap is written separately and uses another random seed.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

ROOT, HERE = Path(sys.argv[1]), Path(__file__).parent
LOGS, TABLES = ROOT / "logs", ROOT / "tables"
NAMES = {"eeg": "Brain Waves Only", "eog": "Eye Movement Only", "emg": "Muscle Activity Only", "average": "Prediction Averaging", "concat": "Concatenation",
         "ours_no_attention": "Ours without Attention", "ours": "Attention + Gate (Proposed)", "ours_no_gate": "Ours without Gate",
         "ours_no_modality_dropout": "Ours without Modality Dropout", "ours_eeg_eog": "Ours, Brain + Eye", "ours_eeg_emg": "Ours, Brain + Muscle", "ours_eog_emg": "Ours, Eye + Muscle"}
OWN = {"Brain waves only": "eeg", "Eye movement only": "eog", "Muscle activity only": "emg", "Prediction averaging": "average", "Concat fusion": "concat",
       "Ours (attention + gate)": "ours", "Ours without attention": "ours_no_attention", "Ours without gate": "ours_no_gate",
       "Ours without modality dropout": "ours_no_modality_dropout", "Ours, brain + eye": "ours_eeg_eog", "Ours, brain + muscle": "ours_eeg_emg", "Ours, eye + muscle": "ours_eog_emg"}
MODES, MAIN = ("eeg", "eog", "emg"), ["eeg", "eog", "emg", "average", "concat", "ours_no_attention", "ours"]
GONE = {"B": "eeg", "E": "eog", "M": "emg", "B+E": "eeg+eog", "B+M": "eeg+emg", "E+M": "eog+emg"}


def read(*parts):
    return json.loads(LOGS.joinpath(*parts).read_text())


def ms(values, d=3):
    return f"{np.mean(values):.{d}f}\u00a0±\u00a0{np.std(values, ddof=1):.{d}f}"


def macro(y, p):
    return f1_score(y, p, labels=range(5), average="macro", zero_division=0)


registry, lock = read("registry.json"), set(read("final_test_lock.json")["run_ids"])
RUNS = {n: r for level in ("1", "4", "6") for n, r in registry[level].items()}
assert sorted(read("done.json"))[:6] == ["1", "2", "3", "4", "5", "6"] and all(len(r) == 5 and set(r) <= lock for r in RUNS.values())
TEST = {n: [dict(np.load(LOGS / r / "test_conditions.npz")) for r in runs] for n, runs in RUNS.items()}
FIRST = TEST["ours"][0]
Y, WHO = FIRST["label"], FIRST["person"]
assert len(Y) == 22615 and all((c["id"] == FIRST["id"]).all() and (c["label"] == Y).all() for cs in TEST.values() for c in cs)
assert all(FIRST[f"has_{m}"].all() for m in MODES)  # no test window lacks a signal, so averaging needs no masks when complete
PRIOR = [read(r, "metrics.json")["train_shares"] for r in RUNS["eeg"]]


def probs(name, key="complete"):
    if name != "average":
        return [c[key] for c in TEST[name]]
    gone = key.split(":")[1].split("+") if key.startswith("missing") else []
    keep = [m for m in MODES if m not in gone]
    return [np.mean([TEST[m][s][key] for m in keep], 0) for s in range(5)]


def f1s(name, key="complete"):
    return [macro(Y, p.argmax(1)) for p in probs(name, key)]


out, trace = {}, []
names = [*MAIN, *(n for n in RUNS if n not in MAIN)]
cache = {n: [p.argmax(1) for p in probs(n)] for n in names}
out["test"] = {NAMES[n]: {"f1": ms([macro(Y, p) for p in cache[n]]), "acc": ms([accuracy_score(Y, p) for p in cache[n]]),
                          "kappa": ms([cohen_kappa_score(Y, p) for p in cache[n]])} for n in names}
n2 = np.full(len(Y), 2)
out["always_n2"] = {"f1": f"{macro(Y, n2):.3f}", "acc": f"{accuracy_score(Y, n2):.3f}", "kappa": f"{cohen_kappa_score(Y, n2):.3f}"}
out["stage"] = {NAMES[n]: [ms([f1_score(Y, p, labels=[k], average=None, zero_division=0)[0] for p in cache[n]]) for k in range(5)] for n in MAIN}
out["missing_all"] = {NAMES[n]: [ms(f1s(n, f"missing:{m}:1")) for m in GONE.values()] for n in MAIN}
place = np.random.default_rng(read(RUNS["ours"][0], "config.json")["config"]["mask_seed"]).permutation(len(Y))  # the same fixed plan as sleepfusion/evaluate.py
RATES = [0, 0.25, 0.5, 0.75, 1]
out["missing"] = {}
for n in MAIN:
    out["missing"][NAMES[n]] = {}
    for g, m in GONE.items():
        lost = [p.argmax(1) for p in probs(n, f"missing:{m}:1")]
        out["missing"][NAMES[n]][g] = {f"{r:g}": [macro(Y, np.where(place < round(r * len(Y)), b, a)) for a, b in zip(cache[n], lost)] for r in RATES}
out["shuffled"] = {NAMES[n]: [ms(f1s(n, k)) for k in ("complete", "shuffled:eog", "shuffled:emg", "shuffled:eog+emg")] for n in ("concat", "average", "ours")}
out["windows"] = np.bincount(Y).tolist()

out["error"], out["cost"], cost = {}, {}, read("cost.json")["models"]
for n, runs in RUNS.items():
    m = [read(r, "metrics.json") for r in runs]
    for r, x in zip(runs, m):
        v = np.load(LOGS / r / "valid_conditions.npz")
        assert np.isclose(macro(v["label"], v["complete"].argmax(1)), x["valid"]["macro_f1"]), r
        assert np.isclose(max(e["valid_macro_f1"] for e in read(r, "epochs.json")), x["valid"]["macro_f1"]), r
    out["error"][NAMES[n]] = [ms([x[s]["macro_f1"] for x in m]) for s in ("train", "valid")]
    if n in cost:
        seconds = np.mean([x["train_seconds"] for x in m])
        assert np.isclose(seconds, cost[n]["train_seconds_per_run"]) and m[0]["parameters"] == cost[n]["parameters"], n
        out["cost"][NAMES[n]] = [f"{m[0]['parameters']:,}", f"{seconds:.0f}", f"{cost[n]['inference_ms_one_window']:.2f}"]

valid = {n: np.mean([read(r, "metrics.json")["valid"]["macro_f1"] for r in RUNS[n]]) for n in (*MODES, "concat")}
assert max(MODES, key=valid.get) == "eeg"

# ---------- paired bootstrap over whole people ----------
people = np.unique(WHO)
code = np.searchsorted(people, WHO)


def tables(name):
    return np.array([np.bincount(code * 25 + Y * 5 + p, minlength=500).reshape(20, 5, 5) for p in cache[name]], float)


def value(t, w, what):  # t: seeds x people x 5 x 5, w: draws x people
    c = np.einsum("dp,spij->sdij", w, t)
    hit = np.einsum("sdii->sdi", c)
    if what == "Accuracy":
        return (hit.sum(-1) / c.sum((-1, -2))).mean(0)
    total = c.sum(-1) + c.sum(-2)
    return np.divide(2 * hit, total, out=np.zeros_like(hit), where=total > 0).mean(-1).mean(0)


w = np.random.default_rng(1).multinomial(20, np.full(20, 1 / 20), 10000).astype(float)
plain, compared, out["significance"] = (lambda s: s.replace("\u00a0", " ")), 0, []


def table(n):
    return list(csv.reader(open(TABLES / f"table_{n}.csv", encoding="utf-8")))[1:]


for (label, what, diff, interval, p, holm, verdict), (rival, metric) in zip(table(2), [(r, m) for r in ("eeg", "concat", "ours_no_attention") for m in ("Macro-F1", "Accuracy")]):
    assert OWN[label] == rival and what == metric
    a, b, one = tables("ours"), tables(rival), np.ones((1, 20))
    boot = value(a, w, what) - value(b, w, what)
    d, (lo, hi) = (value(a, one, what) - value(b, one, what))[0], np.quantile(boot, [0.025, 0.975])
    mine_p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    low, high = map(float, interval.split(" to "))
    assert round(d, 4) == float(diff) and abs(lo - low) < 0.002 and abs(hi - high) < 0.002 and abs(mine_p - float(p)) < 0.02, (label, what, d, lo, hi, mine_p)
    out["significance"].append([NAMES[rival], what, float(diff), low, high, float(p), float(holm), verdict])
    compared += 1

# ---------- must equal the project's own tables ----------
for number in (1, 5, 7):
    for label, *cells in table(number):
        want = out["always_n2"] if label == "Always answer N2" else out["test"][NAMES[OWN[label]]]
        assert cells == [plain(v) for v in want.values()], (number, label, cells, want)
        compared += 3
TITLE = {"B": "Brain waves removed", "E": "Eye movement removed", "M": "Muscle activity removed", "B+E": "Brain waves and Eye movement removed", "B+M": "Brain waves and Muscle activity removed", "E+M": "Eye movement and Muscle activity removed"}
for removed, label, *cells in table(3):
    i = list(TITLE.values()).index(removed)
    assert cells == [plain(ms(v)) for v in out["missing"][NAMES[OWN[label]]][list(GONE)[i]].values()], (removed, label, cells)
    compared += 5
for label, params, seconds, _, one, *_ in table(4):
    assert [params, seconds, one] == out["cost"][NAMES[OWN[label]]], label
    compared += 3
for label, *cells in table(6):
    assert cells == [plain(v) for v in out["shuffled"][NAMES[OWN[label]]]], label
    compared += 4
for label, train, val, test, _ in table(8):
    assert [train, val, test] == [plain(v) for v in (*out["error"][NAMES[OWN[label]]], out["test"][NAMES[OWN[label]]]["f1"])], label
    compared += 3
order = ["eeg", "eog", "emg", "average", "concat", "ours"]
for k, (_, *cells) in enumerate(table(9)):
    assert cells == [plain(out["stage"][NAMES[n]][k]) for n in order], k
    compared += 6
print(compared, "sleep table cells recomputed and equal")

out["missing"] = {n: {g: {r: float(np.mean(v)) for r, v in d.items()} for g, d in x.items()} for n, x in out["missing"].items()}
out["tuned"] = {NAMES[k]: f"{v['lr']} / {v['dropout']} / {v['weight_decay']}" for k, v in read("tuned.json").items()}
out["repeat"], out["checks"] = read("repeat.json"), {"new": read("checks.json"), "first": read("first_check", "checks.json")}
assert out["checks"]["new"]["passed"] and out["repeat"]["difference"] == 0
ids = lambda n: " ".join(sum((RUNS[m] for m in MODES), []) if n == "average" else RUNS[n])
for t, ns in {"Main results, all models": names, "F1 per stage": MAIN, "Missing signals": MAIN, "Shuffled": ["concat", "average", "ours"], "Significance": ["ours", "eeg", "concat", "ours_no_attention"],
              "Training, validation, test": [n for n in names if n != "average"], "Cost": list(cost)}.items():
    trace += [[f"Sleep: {t}", NAMES[n], ids(n)] for n in ns]
trace += [["Sleep: tuned settings", NAMES[n], " ".join(r for r in registry["tune"] if r.startswith(f"sleep_edf-{n}-s"))] for n in read("tuned.json")]
trace.append(["Sleep: repeated seed", NAMES["ours"], out["repeat"]["run_id"]])
(HERE / "results_sleep.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "run_ids_sleep.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["table", "row", "run_ids"], *trace])

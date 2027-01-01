"""Collect the verified film numbers for the paper. Writes results_film.json and run_ids_film.csv.

Run: python collect_film.py ../../film-study/results
Every test score is recomputed here from the saved predictions with scikit-learn, and must equal the tables made by
film-study/scripts/report.py. The bootstrap is written separately and uses another random seed.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT, HERE = Path(sys.argv[1]), Path(__file__).parent
LOGS, TABLES = ROOT / "logs", ROOT / "tables"
NAMES = {"text": "Plot Text Only", "image": "Poster Only", "average": "Prediction Averaging", "concat": "Concatenation",
         "ours_no_attention": "Ours without Attention", "ours": "Attention + Gate (Proposed)", "ours_no_gate": "Ours without Gate",
         "ours_no_modality_dropout": "Ours without Modality Dropout"}
OWN = {"Text only": "text", "Image only": "image", "Prediction averaging": "average", "Concat fusion": "concat", "Ours (attention + gate)": "ours",
       "Ours without attention": "ours_no_attention", "Ours without gate": "ours_no_gate", "Ours without modality dropout": "ours_no_modality_dropout"}
MODES, MAIN, KINDS = ("text", "image"), ["text", "image", "average", "concat", "ours_no_attention", "ours"], ("macro", "weighted", "micro", "samples")
GONE, RATES = {"P": "text", "I": "image"}, [0, 0.25, 0.5, 0.75, 1]


def read(*parts):
    return json.loads(LOGS.joinpath(*parts).read_text())


def ms(values, d=3):
    return f"{np.mean(values):.{d}f}\u00a0±\u00a0{np.std(values, ddof=1):.{d}f}"


def f1(y, p, kind="macro"):
    return f1_score(y, p > 0.5, average=kind, zero_division=0)


registry, lock = read("registry.json"), set(read("final_test_lock.json")["run_ids"])
RUNS = {n: r for level in ("1", "6") for n, r in registry[level].items()}
assert read("done.json") == ["tune", "1", "2", "3", "5", "6"] and all(len(r) == 5 and set(r) <= lock for r in RUNS.values())
TEST = {n: [dict(np.load(LOGS / r / "test_conditions.npz")) for r in runs] for n, runs in RUNS.items()}
FIRST = TEST["ours"][0]
Y = FIRST["label"] > 0.5
assert Y.shape == (7799, 23) and len(set(FIRST["id"])) == 7799 and FIRST["has_text"].all() and FIRST["has_image"].all()
assert all((c["id"] == FIRST["id"]).all() and ((c["label"] > 0.5) == Y).all() for cs in TEST.values() for c in cs)


def probs(name, key="complete"):
    if name != "average":
        return [c[key] for c in TEST[name]]
    keep = [m for m in MODES if key != f"missing:{m}:1"]
    return [np.mean([TEST[m][s][key] for m in keep], 0) for s in range(5)]


out, trace, compared = {}, [], 0
names = [*MAIN, *(n for n in RUNS if n not in MAIN)]
cache = {n: probs(n) for n in names}
out["test"] = {NAMES[n]: {k: ms([f1(Y, p, k) for p in cache[n]]) for k in KINDS} for n in names}
out["every_genre"] = {k: f"{f1(Y, np.ones(Y.shape), k):.3f}" for k in KINDS}
out["genre"] = {NAMES[n]: [ms(v) for v in np.transpose([f1_score(Y, p > 0.5, average=None, zero_division=0) for p in cache[n]])] for n in MAIN}
out["films"], out["true_per_film"] = Y.sum(0).tolist(), f"{Y.sum(1).mean():.1f}"
out["average_per_film"] = f"{np.mean([(p > 0.5).sum(1).mean() for p in cache['average']]):.1f}"
out["missing_all"] = {NAMES[n]: [ms([f1(Y, p) for p in probs(n, f"missing:{m}:1")]) for m in GONE.values()] for n in MAIN}
place = np.random.default_rng(read(RUNS["ours"][0], "config.json")["config"]["mask_seed"]).permutation(len(Y))  # the same fixed plan as filmfusion/evaluate.py
missing = {NAMES[n]: {g: {f"{r:g}": [f1(Y, np.where((place < round(r * len(Y)))[:, None], b, a)) for a, b in zip(cache[n], probs(n, f"missing:{m}:1"))]
                          for r in RATES} for g, m in GONE.items()} for n in MAIN}
out["shuffled"] = {NAMES[n]: [ms([f1(Y, p) for p in probs(n, k)]) for k in ("complete", "shuffled:image", "shuffled:text")] for n in ("concat", "average", "ours")}

out["error"], out["cost"], out["epochs"], cost = {}, {}, {}, read("cost.json")["models"]
for n, runs in RUNS.items():
    m = [read(r, "metrics.json") for r in runs]
    for r, x in zip(runs, m):
        v = np.load(LOGS / r / "valid_conditions.npz")
        assert np.isclose(f1(v["label"] > 0.5, v["complete"]), x["valid"]["macro_f1"]), r
        assert np.isclose(max(e["valid_macro_f1"] for e in read(r, "epochs.json")), x["valid"]["macro_f1"]), r
    out["error"][NAMES[n]] = [ms([x[s]["macro_f1"] for x in m]) for s in ("train", "valid")]
    out["epochs"][NAMES[n]] = f"{np.mean([x['epochs'] for x in m]):.0f}"
    if n in cost:
        seconds = np.mean([x["train_seconds"] for x in m])
        assert np.isclose(seconds, cost[n]["train_seconds_per_run"]) and m[0]["parameters"] == cost[n]["parameters"], n
        out["cost"][NAMES[n]] = [f"{m[0]['parameters']:,}", f"{seconds:.0f}", f"{cost[n]['seconds_per_epoch']:.1f}", f"{cost[n]['inference_ms_one_film']:.2f}"]


def size(w, dims=(768, 384), outputs=23, steps=50):  # parameters of the proposed model at width w, to find the width that was used
    attn = 4 * (w * w + w)
    encoder = lambda d: d * w + w + steps * w + 4 * w + attn + (2 * w * w + 2 * w) + (2 * w * w + w)
    return sum(map(encoder, dims)) + 2 * attn + 4 * w + 4 * w + 2 * (w + 1) + (w * w + w) + (w + 1) * outputs


out["width"] = [w for w in range(4, 513, 4) if f"{size(w):,}" == out["cost"][NAMES["ours"]][0]]
assert len(out["width"]) == 1
out["width"] = out["width"][0]
valid = {n: np.mean([read(r, "metrics.json")["valid"]["macro_f1"] for r in RUNS[n]]) for n in (*MODES, "concat")}
assert valid["text"] > valid["image"]


def table(n):
    return list(csv.reader(open(TABLES / f"table_{n}.csv", encoding="utf-8")))[1:]


# ---------- paired bootstrap over films ----------
def parts(name):
    return [(((p > 0.5) & Y).astype(np.float32), ((p > 0.5).astype(np.float32) + Y)) for p in cache[name]]


def values(w, name):  # w: draws x films
    truth = w @ Y.astype(np.float32)
    f = [2 * (w @ hit) / np.maximum(w @ total, 1e-9) for hit, total in PARTS[name]]
    return np.mean([x.mean(1) for x in f], 0), np.mean([(x * truth).sum(1) / truth.sum(1) for x in f], 0)


RIVALS = ("text", "concat", "ours_no_attention")
PARTS = {n: parts(n) for n in ("ours", *RIVALS)}
rng, boot = np.random.default_rng(1), {n: [] for n in PARTS}
for _ in range(40):
    w = rng.multinomial(len(Y), np.full(len(Y), 1 / len(Y)), 250).astype(np.float32)
    for n in PARTS:
        boot[n].append(values(w, n))
boot = {n: np.concatenate(v, 1) for n, v in boot.items()}
out["significance"] = []
for (label, what, diff, interval, p, holm, verdict), (rival, k) in zip(table(2), [(r, k) for r in RIVALS for k in (0, 1)], strict=True):
    assert OWN[label] == rival and what == ("Macro-F1", "Weighted F1")[k]
    kind = KINDS[k]
    d, b = np.mean([f1(Y, x, kind) for x in cache["ours"]]) - np.mean([f1(Y, x, kind) for x in cache[rival]]), boot["ours"][k] - boot[rival][k]
    low, high = map(float, interval.split(" to "))
    mine_p = 2 * min((b <= 0).mean(), (b >= 0).mean())
    assert round(d, 4) == float(diff) and abs(np.quantile(b, 0.025) - low) < 0.0006 and abs(np.quantile(b, 0.975) - high) < 0.0006 and abs(mine_p - float(p)) < 0.02, (label, what, d, mine_p)
    out["significance"].append([NAMES[rival], what, float(diff), low, high, float(p), float(holm), verdict])
    compared += 1

# ---------- must equal the project's own tables ----------
plain = lambda s: s.replace("\u00a0", " ")
for number in (1, 7):
    for label, *cells in table(number):
        want = out["every_genre"] if label == "Always choose every genre" else out["test"][NAMES[OWN[label]]]
        assert cells == [plain(v) for v in want.values()], (number, label, cells, want)
        compared += 4
for removed, label, *cells in table(3):
    g = {"Plot text removed": "P", "Poster image removed": "I"}[removed]
    assert cells == [plain(ms(v)) for v in missing[NAMES[OWN[label]]][g].values()], (removed, label, cells)
    compared += 5
for label, params, seconds, epoch, one, _ in table(4):
    assert [params, seconds, epoch, one] == out["cost"][NAMES[OWN[label]]], label
    compared += 4
for label, *cells in table(6):
    assert cells == [plain(v) for v in out["shuffled"][NAMES[OWN[label]]]], label
    compared += 3
for label, train, val, test, _ in table(8):
    assert [train, val, test] == [plain(v) for v in (*out["error"][NAMES[OWN[label]]], out["test"][NAMES[OWN[label]]]["macro"])], label
    compared += 3
out["genres"] = []
for k, (label, *cells) in enumerate(table(9)):
    name, count = label.rstrip(")").split(" (")
    out["genres"].append(name)
    assert int(count.replace(",", "")) == out["films"][k] and cells == [plain(out["genre"][NAMES[n]][k]) for n in ("text", "image", "average", "concat", "ours")], label
    compared += 5
print(compared, "film table cells recomputed and equal")

out["missing"] = {n: {g: {r: float(np.mean(v)) for r, v in d.items()} for g, d in x.items()} for n, x in missing.items()}
out["prior"] = out["missing_all"][NAMES["text"]][0].split("\u00a0")[0]  # a model with nothing left answers with the training shares
out["tuned"] = {NAMES[k]: f"{v['lr']} / {v['dropout']} / {v['weight_decay']}" for k, v in read("tuned.json").items()}
out["repeat"], out["checks"], out["versions"] = read("repeat.json"), read("checks.json"), read("cost.json")["environment"]
assert out["checks"]["passed"] and len(out["checks"]["checks"]) == 7 and out["repeat"]["difference"] == 0
ids = lambda n: " ".join(sum((RUNS[m] for m in MODES), []) if n == "average" else RUNS[n])
for t, ns in {"Main results, all models": names, "F1 per genre": MAIN, "Missing modalities": MAIN, "Shuffled": ["concat", "average", "ours"], "Significance": ["ours", *RIVALS],
              "Training, validation, test": [n for n in names if n != "average"], "Cost": list(cost)}.items():
    trace += [[f"Film: {t}", NAMES[n], ids(n)] for n in ns]
trace += [["Film: tuned settings", NAMES[n], " ".join(r for r in registry["tune"] if r.startswith(f"mm_imdb-{n}-s"))] for n in read("tuned.json")]
trace.append(["Film: repeated seed", NAMES["ours"], out["repeat"]["run_id"]])
(HERE / "results_film.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "run_ids_film.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["table", "row", "run_ids"], *trace])

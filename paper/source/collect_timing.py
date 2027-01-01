"""Collect the verified new-people sleep test for the paper. Writes results_timing.json and run_ids_timing.csv.

Run: python collect_timing.py <timing-test folder> <sleep-study/results folder> <folder with ST-subjects.xls (as subj.xls), the telemetry
Hypnogram files and the first 4 KB of each PSG file (*.head) from https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/>
The stage labels are rebuilt here from PhysioNet's own files, without the test's code, and every score is recomputed from the
saved predictions. The bootstrap uses another random seed.
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import xlrd
from sklearn.metrics import f1_score

TEST, SLEEP, RAW, HERE = Path(sys.argv[1]) / "results", Path(sys.argv[2]) / "logs", Path(sys.argv[3]), Path(__file__).parent
STAGE = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}
MODELS = ("ours", "concat", "ours_no_attention")
RUNS = {m: json.loads((SLEEP / "registry.json").read_text())["1"][m] for m in MODELS}


def header(b):
    ns = int(b[252:256])
    field = lambda skip, size: [b[256 + skip * ns + size * i:256 + skip * ns + size * (i + 1)].decode("latin1").strip() for i in range(ns)]
    return int(b[184:192]), int(b[236:244]), float(b[244:252]), field(0, 16), [int(v) for v in field(216, 8)]


def stretches(path):  # (start, length, stage) of every scored stretch in an EDF+ annotation file
    b = path.read_bytes()
    size, _, _, names, counts = header(b)
    out, pos = [], size
    while pos + 2 * sum(counts) <= len(b):
        for name, n in zip(names, counts):
            if name == "EDF Annotations":
                for item in b[pos:pos + 2 * n].split(b"\x00"):
                    m = re.match(rb"([+-][\d.]+)\x15([\d.]+)\x14(.+?)\x14", item)
                    if m:
                        out.append((float(m[1]), float(m[2]), m[3].decode().replace("Sleep stage ", "")))
            pos += 2 * n
    return out


def labels(column):  # placebo: column 3, temazepam: column 5
    sheet, y, who = xlrd.open_workbook(RAW / "subj.xls").sheet_by_index(0), [], []
    for r in range(2, sheet.nrows):
        row = sheet.row_values(r)
        stem = f"ST7{int(row[0]):02d}{int(row[column])}"
        marks = [s for s in stretches(next(RAW.glob(stem + "*Hypnogram.edf"))) if s[2] in STAGE]
        sleep = [s for s in marks if s[2] != "W"]
        first, last = sleep[0][0] - 1800, sleep[-1][0] + sleep[-1][1] + 1800
        stage = {k: STAGE[t] for a, d, t in marks for k in range(int(a // 30), int((a + d) // 30)) if first <= 30 * k < last}
        _, records, seconds, *_ = header(next(RAW.glob(stem + "*PSG.edf.head")).read_bytes())
        keep = [k for k in sorted(stage) if 30 * k >= 300 and 30 * k + 330 <= records * seconds]  # room for a 5-minute shift
        y += [stage[k] for k in keep]
        who += [r - 2] * len(keep)
    return np.array(y), np.array(who)


def curves(group, y, who, weight):  # score per model and condition: the real value first, then the bootstrap draws
    out, n = {}, who.max() + 1
    for m in MODELS:
        parts = {}
        for run in RUNS[m]:
            saved = np.load(TEST / "predictions" / group / f"{run}.npz")
            assert len(saved["delay@0"]) == len(y)
            for key in ("delay@0", "delay@30", "delay@-30", "delay@300", "delay@-300", "together", "apart"):
                for p in np.atleast_2d(saved[key]):
                    c = (weight @ np.bincount(who * 25 + y * 5 + p, minlength=25 * n).reshape(n, 25)).reshape(-1, 5, 5)
                    hit = np.einsum("dii->di", c)
                    parts.setdefault(key, []).append((2 * hit / np.maximum(c.sum(1) + c.sum(2), 1)).mean(1))
        s = {k: np.mean(v, 0) for k, v in parts.items()}
        out[m] = {"normal": s["delay@0"], "30 s": (s["delay@30"] + s["delay@-30"]) / 2, "300 s": (s["delay@300"] + s["delay@-300"]) / 2, "together": s["together"], "apart": s["apart"]}
        out[m]["seeds"] = [f1_score(y, np.load(TEST / "predictions" / group / f"{r}.npz")["delay@0"], average="macro") for r in RUNS[m]]
    return out


KEY = {"normal": "off0", "30 s": "off30", "300 s": "off300", "together": "together", "apart": "apart"}
result, compared = {}, 0
for group, column in (("new", 3), ("new_drug", 5)):
    y, who = labels(column)
    theirs = json.loads((TEST / f"report_{group}.json").read_text())
    assert (len(y), who.max() + 1, np.bincount(y).tolist()) == (theirs["windows"], theirs["people"], theirs["stage_counts"])
    n = who.max() + 1
    draws = np.random.default_rng(7).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
    s = curves(group, y, who, np.vstack([np.ones((1, n)), draws]))
    for m in MODELS:
        assert np.isclose(np.mean(s[m]["seeds"]), s[m]["normal"][0])  # own formula against scikit-learn
        for k, name in KEY.items():
            assert abs(s[m][k][0] - theirs["score"][m][name]) < 1e-9, (group, m, k)
            compared += 1

    def line(v, want):
        global compared
        low, high = np.quantile(v[1:], [0.025, 0.975])
        assert abs(v[0] - want["value"]) < 1e-9 and abs(low - want["low"]) < 0.0008 and abs(high - want["high"]) < 0.0008, (v[0], low, high, want)
        mine = 2 * min((v[1:] <= 0).mean(), (v[1:] >= 0).mean())
        q = min(max(want["p"] / 2, 0.001), 0.999)  # allow for the chance error of two bootstraps with 10,000 draws each
        assert abs(mine - want["p"]) < 4 * 2 * (2 * q * (1 - q) / 10000) ** 0.5, (mine, want["p"])
        compared += 1
        return want

    lead = {r: {k: line(s["ours"][k] - s[r][k], theirs["gap"][r][name]) for k, name in KEY.items()} for r in MODELS[1:]}
    shrink = {r: {"mixed": line((s["ours"]["together"] - s[r]["together"]) - (s["ours"]["apart"] - s[r]["apart"]), theirs["shrink"][f"A|{r}"]),
                  "30 s": line((s["ours"]["normal"] - s[r]["normal"]) - (s["ours"]["30 s"] - s[r]["30 s"]), theirs["shrink"][f"B|{r}"])} for r in MODELS[1:]}
    ps = sorted((v["p"], r, k) for r, d in shrink.items() for k, v in d.items())
    running = 0
    for i, (p, r, k) in enumerate(ps):
        running = max(running, min(1, (4 - i) * p))
        assert np.isclose(running, shrink[r][k]["p_holm"])
    result[group] = {"people": int(n), "windows": len(y), "score": {m: {k: float(s[m][k][0]) for k in KEY} for m in MODELS},
                     "seeds": {m: f"{np.mean(s[m]['seeds']):.3f}\u00a0±\u00a0{np.std(s[m]['seeds'], ddof=1):.3f}" for m in MODELS}, "lead": lead, "shrink": shrink}
print(compared, "values of the new-people test recomputed and equal")
sheet = xlrd.open_workbook(RAW / "subj.xls").sheet_by_index(0)
ages = [int(sheet.cell_value(r, 1)) for r in range(2, sheet.nrows)]
result["ages"], result["valid"] = [min(ages), max(ages)], json.loads((TEST / "report_valid.json").read_text())["gap"]["concat"]["off0"]
(HERE / "results_timing.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
with open(HERE / "run_ids_timing.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["table", "row", "run_ids"], *[["Sleep: new people and shifted signals", m, " ".join(RUNS[m])] for m in MODELS]])

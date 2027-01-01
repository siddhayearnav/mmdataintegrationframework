"""Out-of-sync test. See PLAN.md. Usage: python timing_test.py prepare|run|report GROUP..   groups: valid (rehearsal), new, new_drug, old"""

import json
import multiprocessing as mp
import re
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "sleep-study"  # its trained models (runs/) and data (data/) are needed
sys.path.insert(0, str(STUDY))
from sleepfusion import data as D
from sleepfusion.train import load_run
import pyedflib

CFG = yaml.safe_load((STUDY / "configs/sleep.yaml").read_text())
RUNS = STUDY / "runs"
OUT = HERE / "work"  # prepared recordings, answers and reports; raw_st/ holds the Sleep Telemetry files
DELAYS = [0] + [s * d for d in (6, 14, 30, 60, 300) for s in (1, -1)]  # seconds
DRAWS, STEPS, MODELS = 10, 15, ("ours", "concat", "ours_no_attention")


def annotations(path):
    """Own reader: some of the new stage files have a header that pyedflib refuses."""
    b = Path(path).read_bytes()
    size, ns = int(b[184:192]), int(b[252:256])
    label = [b[256 + 16 * i : 272 + 16 * i].decode().strip() for i in range(ns)]
    count = [int(b[256 + 216 * ns + 8 * i : 264 + 216 * ns + 8 * i]) for i in range(ns)]
    out, rec, pos = [], 2 * sum(count), size
    while pos + rec <= len(b):
        o = pos
        for l, c in zip(label, count):
            if l == "EDF Annotations":
                for tal in b[o : o + 2 * c].split(b"\x00"):
                    m = re.match(rb"([+-][\d.]+)\x15([\d.]+)\x14(.+?)\x14", tal)
                    if m:
                        out.append((float(m[1]), float(m[2]), m[3].decode().replace("Sleep stage ", "")))
            o += 2 * c
        pos += rec
    return out


def signals(psg, telemetry):
    out = {}
    with pyedflib.EdfReader(str(psg)) as f:
        names = f.getSignalLabels()
        for mode, chans in D.CHANNELS.items():
            for c in chans:
                i = names.index(c)
                rate, x = int(f.getSampleFrequency(i)), f.readSignal(i)
                if telemetry and mode != "emg":
                    x = sosfilt(butter(1, 0.5, "high", fs=rate, output="sos"), x)
                elif telemetry:
                    x = np.abs(sosfilt(butter(1, 16, "high", fs=rate, output="sos"), x))
                    x = sosfilt(butter(1, 0.7, "low", fs=rate, output="sos"), x)[rate - 1 :: rate]
                    rate = 1
                out[mode, c] = (rate, x)
    return out


def files(group):
    if group.startswith("new"):
        import xlrd

        s = xlrd.open_workbook(OUT / "raw_st/ST-subjects.xls").sheet_by_index(0)
        col = 5 if group == "new_drug" else 3
        for r in range(2, s.nrows):
            v = s.row_values(r)
            stem = f"ST7{int(v[0]):02d}{int(v[col])}"
            yield (
                f"ST{int(v[0]):02d}",
                *[next((OUT / "raw_st").glob(stem + "*" + k)) for k in ("PSG.edf", "Hypnogram.edf")],
            )
    else:
        people = json.loads((STUDY / "data/sleep_edf/people.json").read_text())
        for p, v in people.items():
            if v["split"] == {"valid": "valid", "old": "test"}[group]:
                psg = STUDY / "data/raw" / v["recording"]
                yield p, psg, next((STUDY / "data/raw").glob(psg.name[:6] + "*Hypnogram.edf"))


def prepare(group):
    tele, d, nights = group.startswith("new"), CFG["data"], []
    for person, psg, hyp in files(group):
        lab = D.window_labels(annotations(hyp), d["wake_margin_minutes"])
        sig = signals(psg, tele)
        secs = min(len(x) / r for r, x in sig.values())
        keep = np.array([k for k in sorted(lab) if k * 30 - 300 >= 0 and k * 30 + 330 <= secs])
        nights.append((person, sig, keep, np.array([lab[k] for k in keep]), len(lab)))
    factor = 1.0
    if tele:  # label-free: one factor for both kinds of night, taken from the placebo nights
        fp = OUT / "emg_factor.json"
        if group == "new":
            tr = D.read_arrays(STUDY / "data/sleep_edf", "train")
            med = float(np.median(tr["emg"][tr["emg_mask"]]))
            mine = float(np.median(np.concatenate([s["emg", "EMG submental"][1] for _, s, *_ in nights])))
            fp.write_text(json.dumps({"train_median": med, "new_median": mine, "factor": med / mine}))
        factor = json.loads(fp.read_text())["factor"]
    parts = []
    for person, sig, keep, y, total in nights:
        row = {"label": y, "person": np.array([person] * len(y)), "window": keep}
        for mode, chans in D.CHANNELS.items():
            for delay in DELAYS if mode != "eeg" else [0]:
                feats, live = [], np.zeros(len(keep), bool)
                for c in chans:
                    rate, x = sig[mode, c]
                    w = x[((keep * 30 + delay) * rate)[:, None] + np.arange(30 * rate)]
                    live |= w.std(1) > 0
                    if mode == "emg":
                        w = np.clip(w * factor, -5, 5) if tele else w
                        feats.append(w.reshape(len(w), STEPS, -1).astype(np.float32))
                    else:
                        feats.append(D.spectrum(w, rate, d["step_seconds"], d["max_hz"]))
                row[f"{mode}@{delay}"], row[f"{mode}_mask@{delay}"] = (
                    np.concatenate(feats, -1),
                    np.repeat(live[:, None], STEPS, 1),
                )
        parts.append(row)
        print(group, person, total, "->", len(y), np.bincount(y, minlength=5), flush=True)
    np.savez(OUT / f"{group}.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def rotations(n):
    """draws x windows x 3 modes, for 'together' and 'apart'. Every single signal's amount is uniform over 0..14 in both."""
    rng = np.random.default_rng(4242)
    same = np.repeat(rng.integers(0, STEPS, (DRAWS, n, 1)), 3, 2)
    return same, np.argsort(rng.random((DRAWS, n, STEPS)), 2)[:, :, :3]  # apart: three different amounts


def score(job):
    group, name, rid = job
    torch.set_num_threads(1)
    out = OUT / group / f"{rid}.npz"
    if out.exists():
        return rid
    z = np.load(OUT / f"{group}.npz")
    stats = D.fit_stats(D.read_arrays(STUDY / "data/sleep_edf", "train"))
    X, M = {}, {}
    for key in z.files:
        m = key.split("@")[0]
        if m in D.MODES:
            mk = torch.from_numpy(z[key.replace("@", "_mask@")])
            M[key] = mk
            mean, std = stats[m]
            X[key] = ((torch.from_numpy(z[key]).float() - mean) / std).clamp(-10, 10) * mk.unsqueeze(-1)
    n = len(z["label"])
    model, _ = load_run(RUNS, rid, {m: X[f"{m}@0"].shape[-1] for m in D.MODES}, "cpu")
    model.eval()

    @torch.no_grad()
    def go(delay=0, rot=None):
        res = []
        for r in torch.arange(n).split(512):
            x = {m: X[f"{m}@{delay if m != 'eeg' else 0}"][r] for m in D.MODES}
            mk = {m: M[f"{m}@{delay if m != 'eeg' else 0}"][r] for m in D.MODES}
            if rot is not None:
                for j, m in enumerate(D.MODES):
                    idx = (torch.arange(STEPS)[None] - torch.from_numpy(rot[r.numpy(), j])[:, None]) % STEPS
                    x[m] = x[m].gather(
                        1, idx[..., None].expand_as(x[m])
                    )  # masks are whole-window, so they don't change
            res.append(model(x, mk).argmax(1))
        return torch.cat(res).numpy().astype(np.int8)

    preds = {f"delay@{d}": go(d) for d in DELAYS}
    same, apart = rotations(n)
    preds["together"], preds["apart"] = (np.stack([go(rot=t[k]) for k in range(DRAWS)]) for t in (same, apart))
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **preds)
    print(group, rid, flush=True)
    return rid


def f1(c):
    tp = np.einsum("...ii->...i", c)
    den = c.sum(-1) + c.sum(-2)
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(-1)


def report(group):
    z = np.load(OUT / f"{group}.npz")
    y = z["label"]
    names, g = np.unique(z["person"], return_inverse=True)
    P = len(names)
    reg = json.loads((RUNS / "registry.json").read_text())["1"]
    conds = [f"delay@{d}" for d in DELAYS] + ["together", "apart"]
    pick = np.random.default_rng(0).integers(0, P, (10000, P))
    W = np.stack([(pick == k).sum(1) for k in range(P)], 1).astype(float)
    W = np.vstack([np.ones((1, P)), W])
    S, seeds = {}, {}
    for name in MODELS:
        for c in conds:
            tot, n, own = 0, 0, []
            for rid in reg[name]:
                p = np.atleast_2d(np.load(OUT / group / f"{rid}.npz")[c])
                acc = []
                for q in p:
                    t = np.bincount(g * 25 + y * 5 + q, minlength=P * 25).reshape(P, 25).astype(float)
                    v = f1((W @ t).reshape(-1, 5, 5))
                    tot = tot + v
                    n += 1
                    acc.append(v[0])
                own.append(float(np.mean(acc)))
            S[name, c] = tot / n
            seeds[name, c] = own
    for name in MODELS:
        for d in (6, 14, 30, 60, 300):
            S[name, f"off{d}"] = (S[name, f"delay@{d}"] + S[name, f"delay@-{d}"]) / 2
        S[name, "off0"] = S[name, "delay@0"]

    def line(v):
        b = v[1:]
        tail = min((b <= 0).sum(), (b >= 0).sum())
        return dict(
            value=float(v[0]),
            low=float(np.quantile(b, 0.025)),
            high=float(np.quantile(b, 0.975)),
            p=float(min(1, 2 * (tail + 1) / 10001)),
        )

    gap = lambda r, c: S["ours", c] - S[r, c]
    R = {
        "group": group,
        "people": P,
        "windows": len(y),
        "stage_counts": np.bincount(y, minlength=5).tolist(),
        "score": {},
        "gap": {},
        "shrink": {},
    }
    allc = ["off0", "off6", "off14", "off30", "off60", "off300", "together", "apart"]
    for name in MODELS:
        R["score"][name] = {c: float(S[name, c][0]) for c in allc}
    R["seed_scores"] = {f"{a}|{b}": v for (a, b), v in seeds.items()}
    for r in MODELS[1:]:
        R["gap"][r] = {c: line(gap(r, c)) for c in allc}
        R["shrink"][f"A|{r}"], R["shrink"][f"B|{r}"] = (
            line(gap(r, "together") - gap(r, "apart")),
            line(gap(r, "off0") - gap(r, "off30")),
        )
    R["own_loss_A"] = {m: line(S[m, "together"] - S[m, "apart"]) for m in MODELS}
    R["own_loss_B"] = {m: line(S[m, "off0"] - S[m, "off30"]) for m in MODELS}
    keys = list(R["shrink"])
    ps = np.array([R["shrink"][k]["p"] for k in keys])
    run = 0
    for i, k in enumerate(np.argsort(ps)):
        run = max(run, min(1, (len(ps) - i) * ps[k]))
        R["shrink"][keys[k]]["p_holm"] = float(run)
    (OUT / f"report_{group}.json").write_text(json.dumps(R, indent=1))
    f = lambda d: (
        f"{d['value']:+.4f} [{d['low']:+.4f},{d['high']:+.4f}] p={d['p']:.4f}"
        + (f" holm={d['p_holm']:.4f}" if "p_holm" in d else "")
    )
    print(f"\n== {group}: {P} people, {len(y)} windows, stages {R['stage_counts']}")
    for m in MODELS:
        print(m.ljust(18), {c: round(v, 4) for c, v in R["score"][m].items()})
    for r in MODELS[1:]:
        for c in allc:
            print("gap ours -", r, c.ljust(9), f(R["gap"][r][c]))
    for k in keys:
        print("SHRINK", k.ljust(20), f(R["shrink"][k]))
    for m in MODELS:
        print("own loss", m, "A", f(R["own_loss_A"][m]), "| B", f(R["own_loss_B"][m]))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what, groups = sys.argv[1], sys.argv[2:]
    if what == "run":
        reg = json.loads((RUNS / "registry.json").read_text())["1"]
        with mp.get_context("spawn").Pool(4) as pool:
            list(pool.imap_unordered(score, [(g, n, r) for g in groups for n in MODELS for r in reg[n]], 1))
    else:
        for g in groups:
            {"prepare": prepare, "report": report}[what](g)

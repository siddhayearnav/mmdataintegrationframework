"""Run one step of the plan: tune, 1, 2, 3, 4, 5 or 6. Safe to stop and start again.

  tune  8 settings for each must-have model, scored on validation
  1     brain, eye and muscle signal alone, concat, ours and ours without attention, 5 seeds each, plus one repeated seed
  2     the same models with modes removed at 0/25/50/75/100%
  3     training time, inference time and parameter count
  4     two-mode combinations (prediction averaging is computed from level 1)
  5     eye and muscle signals shuffled between windows
  6     our model without the gate, without modality dropout
"""
import multiprocessing as mp
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from _common import DEVICE, load_config, load_data, parser

from sleepfusion.data import MODES
from sleepfusion.evaluate import base_conditions, predict
from sleepfusion.experiments import MUST_HAVE, level_specs, make_spec, read, tuned_hyper, tuning_specs
from sleepfusion.models import count_parameters
from sleepfusion.train import environment, load_run, run_id, train_run, write_json

ORDER = ["tune", "1", "2", "3", "4", "5", "6"]
WORKER = {}


def save_conditions(runs, rid, split, split_name, cfg):
    out = Path(runs) / rid / f"{split_name}_conditions.npz"
    if out.exists():
        return
    model, _ = load_run(runs, rid, {m: split.x[m].shape[-1] for m in MODES}, DEVICE)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, label=split.label.numpy(), id=split.id, person=split.person,
             **{f"has_{m}": split.mask[m].any(1).numpy() for m in MODES}, **base_conditions(model, split, cfg))
    tmp.replace(out)


def start_worker(args, cfg):
    torch.set_num_threads(1)  # one core per model; also makes a rerun give the same numbers
    WORKER.update(args=args, cfg=cfg, data=load_data(args, cfg))


def job(spec, folder, conditions):
    rid = train_run(spec, WORKER["cfg"], WORKER["data"], folder, DEVICE, log=lambda t: print(t, flush=True))
    if conditions:
        save_conditions(folder, rid, WORKER["data"]["valid"], "valid", WORKER["cfg"])
    return rid


def train_all(jobs, args, cfg):
    """jobs: (spec, folder, conditions). Results come back in the same order."""
    with ProcessPoolExecutor(args.workers, mp.get_context("spawn"), start_worker, (args, cfg)) as pool:
        return list(pool.map(job, *zip(*jobs)))


def measure_cost(name, runs, valid):
    """Time on this machine, one CPU thread, nothing else running."""
    metrics = [read(runs / r / "metrics.json") for r in read(runs / "registry.json")["1"][name]]
    rid = metrics[0]["run_id"]
    model, _ = load_run(runs, rid, {m: valid.x[m].shape[-1] for m in MODES}, DEVICE)

    def timed(n, repeats):
        part, times = valid.subset(range(n)), []
        for i in range(repeats + 5):
            start = time.perf_counter()
            predict(model, part)
            if i >= 5:  # the first few are warm-up
                times.append(time.perf_counter() - start)
        return 1000 * float(np.median(times))

    batch = min(64, len(valid))
    return {"run_id": rid, "parameters": count_parameters(model), "inference_ms_one_window": timed(1, 50),
            "inference_ms_per_window_in_batch": timed(batch, 30) / batch,
            "train_seconds_per_run": float(np.mean([m["train_seconds"] for m in metrics])),
            "seconds_per_epoch": float(np.mean([m["train_seconds"] / m["epochs"] for m in metrics])),
            "train_run_ids": [m["run_id"] for m in metrics]}


def main():
    p = parser(__doc__)
    p.add_argument("level", choices=ORDER)
    args = p.parse_args()
    cfg, runs = load_config(args), Path(args.runs)
    checks, done = read(runs / "checks.json"), read(runs / "done.json") or []
    if not (checks and checks["passed"]):
        sys.exit("The correctness checks have not all passed. Run scripts/check.py first.")
    if any(level not in done for level in ORDER[:ORDER.index(args.level)]):
        sys.exit(f"Finish the earlier steps first. Done so far: {done or 'none'}")
    if (runs / "final_test_lock.json").exists():
        sys.exit("The test set has been used, so the experiments are frozen.")
    registry = read(runs / "registry.json") or {}

    if args.level == "tune":
        specs = tuning_specs(cfg)
        ids, tuned = train_all([(s, runs, False) for s in specs], args, cfg), {}
        for name in MUST_HAVE:
            scored = [(-read(runs / rid / "metrics.json")["valid"]["macro_f1"], i)
                      for i, (s, rid) in enumerate(zip(specs, ids)) if s["name"] == name]
            i = min(scored)[1]
            tuned[name] = {k: specs[i][k] for k in ("lr", "dropout", "weight_decay")}
            print(f"  best for {name}: {tuned[name]} ({ids[i]})")
        registry["tune"] = ids
        write_json(runs / "tuned.json", tuned)
    elif args.level in ("1", "4", "6"):
        tuned = read(runs / "tuned.json")
        specs = level_specs(int(args.level), cfg, tuned)
        jobs = [(s, runs, True) for s in specs]
        if args.level == "1":  # does the same seed give the same answer twice?
            again = make_spec("ours", cfg["seeds"][0], cfg, tuned_hyper("ours", tuned))
            jobs.append((again, runs / "repeat", False))
        ids, groups = train_all(jobs, args, cfg), {}
        for s, rid in zip(specs, ids):
            groups.setdefault(s["name"], []).append(rid)
        registry[args.level] = groups
        if args.level == "1":
            rid = run_id(again, cfg)
            a, b = (read(f / rid / "metrics.json")["valid"]["macro_f1"] for f in (runs, runs / "repeat"))
            write_json(runs / "repeat.json", {"run_id": rid, "first": a, "second": b, "difference": abs(a - b)})
            print(f"  repeated seed: validation macro-F1 {a:.4f} then {b:.4f}")
            if abs(a - b) > 0.02:
                sys.exit("STOP: the same seed gave a clearly different result.")
    elif args.level in ("2", "5"):  # predictions were saved with level 1; make sure none is missing
        valid = load_data(args, cfg)["valid"]
        for ids in registry["1"].values():
            for rid in ids:
                save_conditions(runs, rid, valid, "valid", cfg)
    elif args.level == "3":
        torch.set_num_threads(1)
        valid = load_data(args, cfg)["valid"]
        write_json(runs / "cost.json", {"environment": environment(DEVICE),
                                        "models": {n: measure_cost(n, runs, valid) for n in MUST_HAVE},
                                        "peak_process_memory_mb_with_data": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    write_json(runs / "registry.json", registry)
    write_json(runs / "done.json", done if args.level in done else done + [args.level])
    print(f"Step {args.level} finished. Now run scripts/report.py and look at the results before going on.")


if __name__ == "__main__":
    main()

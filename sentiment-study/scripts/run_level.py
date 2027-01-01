"""Run one step of the plan: tune, 1, 2, 3, 4, 5 or 6. Safe to stop and start again.

  tune  8 settings for each must-have model, scored on validation
  1     text, audio, video, concat, ours and ours without attention, 5 seeds each, plus one repeated seed
  2     the same models with modes removed at 0/25/50/75/100%
  3     training time, inference time, memory and parameter count
  4     two-mode combinations (prediction averaging is computed from level 1)
  5     audio and video shuffled between clips
  6     our model without the gate, without modality dropout
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from _common import load_config, load_data, parser, pick_device

from msa.data import MODES
from msa.evaluate import all_conditions, predict
from msa.experiments import MUST_HAVE, level_specs, make_spec, read, tuned_hyper, tuning_specs
from msa.models import build, count_parameters
from msa.train import environment, load_run, run_id, train_run, write_json

ORDER = ["tune", "1", "2", "3", "4", "5", "6"]


def save_conditions(runs, rid, data, split_name, cfg, device):
    """Predictions with everything present, with modes removed and with modes shuffled."""
    out = runs / rid / f"{split_name}_conditions.npz"
    if out.exists():
        return
    split = data[split_name]
    model, _ = load_run(runs, rid, {m: split.x[m].shape[-1] for m in MODES}, device)
    preds = all_conditions(model, split, cfg)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, label=split.label.cpu().numpy(), id=split.id, source_video=split.source_video,
             **{f"has_{m}": split.mask[m].any(1).cpu().numpy() for m in MODES}, **preds)
    tmp.replace(out)


def measure_cost(name, rid, runs, data, cfg, device):
    """Time and memory on this machine. Compare models only when they were measured on the same one."""
    valid, train = data["valid"], data["train"]
    in_dims = {m: valid.x[m].shape[-1] for m in MODES}
    model, saved = load_run(runs, rid, in_dims, device)
    cuda = device.type == "cuda"

    def timed(clips, repeats):
        part = valid.subset(range(clips))
        times = []
        for i in range(repeats + 5):
            if cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            predict(model, part)
            if i >= 5:  # the first few are warm-up
                times.append(time.perf_counter() - start)
        return 1000 * float(np.median(times))

    batch = min(64, len(valid))
    cost = {"run_id": rid, "parameters": count_parameters(model),
            "inference_ms_one_clip": timed(1, 50), "inference_ms_per_clip_in_batch": timed(batch, 30) / batch}
    metrics = [read(runs / r / "metrics.json") for r in read(runs / "registry.json")["1"][name]]
    cost["train_seconds_per_run"] = float(np.mean([m["train_seconds"] for m in metrics]))
    cost["seconds_per_epoch"] = float(np.mean([m["train_seconds"] / m["epochs"] for m in metrics]))
    cost["train_run_ids"] = [m["run_id"] for m in metrics]
    cost["train_devices"] = sorted({read(runs / m["run_id"] / "environment.json")["device"] for m in metrics})
    if cuda:  # one real training step on a fresh copy, to see peak memory
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()  # the dataset itself sits on the GPU; leave it out
        fresh, _ = build(saved["spec"], in_dims, saved["config"])
        fresh.to(device).train()
        opt = torch.optim.AdamW(fresh.parameters())
        n = min(cfg["train"]["batch_size"], len(train))
        for _ in range(3):
            opt.zero_grad()
            pred = fresh({m: train.x[m][:n] for m in MODES}, {m: train.mask[m][:n] for m in MODES})
            (pred - train.label[:n]).abs().mean().backward()
            opt.step()
        cost["peak_train_memory_mb"] = (torch.cuda.max_memory_allocated() - before) / 2**20
    else:
        cost["peak_train_memory_mb"] = None  # only measured on a GPU
    return cost


def main():
    p = parser(__doc__)
    p.add_argument("level", choices=ORDER)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg, device, runs = load_config(args), pick_device(), Path(args.runs)
    checks, done = read(runs / "checks.json"), read(runs / "done.json") or []
    if not (checks and checks["passed"]):
        sys.exit("The correctness checks have not all passed. Run scripts/check.py first.")
    earlier = ORDER[:ORDER.index(args.level)]
    if any(level not in done for level in earlier):
        sys.exit(f"Finish the earlier steps first. Done so far: {done or 'none'}")
    if (runs / "final_test_lock.json").exists():
        if args.level in done:
            print(f"Step {args.level} is already finished, and the experiments are frozen.")
            return
        sys.exit("The test set has been used, so the experiments are frozen.")
    print(f"Step {args.level} on {device}")
    data, registry = load_data(args, cfg, device), read(runs / "registry.json") or {}
    train = lambda spec, folder=runs: train_run(spec, cfg, data, folder, device)

    if args.level == "tune":
        trials = [(s, train(s)) for s in tuning_specs(cfg)]
        tuned = {}
        for name in MUST_HAVE:
            scored = [(read(runs / rid / "metrics.json")["valid"]["mae"], i) for i, (s, rid) in enumerate(trials)
                      if s["name"] == name]
            spec, rid = trials[min(scored)[1]]
            tuned[name] = {k: spec[k] for k in ("lr", "dropout", "weight_decay")}
            print(f"  best for {name}: {tuned[name]} ({rid})")
        registry["tune"] = [rid for _, rid in trials]
        write_json(runs / "tuned.json", tuned)
    elif args.level in ("1", "4", "6"):
        tuned, ids = read(runs / "tuned.json"), {}
        for spec in level_specs(int(args.level), cfg, tuned):
            rid = train(spec)
            save_conditions(runs, rid, data, "valid", cfg, device)
            ids.setdefault(spec["name"], []).append(rid)
        registry[args.level] = ids
        if args.level == "1":  # does the same seed give the same answer twice?
            spec = make_spec("ours", cfg["seeds"][0], cfg, tuned_hyper("ours", tuned))
            again = train(spec, runs / "repeat")
            a, b = (read(f / run_id(spec, cfg) / "metrics.json")["valid"]["mae"] for f in (runs, runs / "repeat"))
            write_json(runs / "repeat.json", {"run_id": again, "first": a, "second": b, "difference": abs(a - b)})
            print(f"  repeated seed: validation MAE {a:.4f} then {b:.4f}")
            if abs(a - b) > 0.02:
                sys.exit("STOP: the same seed gave a clearly different result.")
    elif args.level in ("2", "5"):  # predictions were saved with level 1; make sure none is missing
        for ids in registry["1"].values():
            for rid in ids:
                save_conditions(runs, rid, data, "valid", cfg, device)
    elif args.level == "3":
        costs = {name: measure_cost(name, registry["1"][name][0], runs, data, cfg, device) for name in MUST_HAVE}
        write_json(runs / "cost.json", {"environment": environment(device), "models": costs})

    write_json(runs / "registry.json", registry)
    write_json(runs / "done.json", done if args.level in done else done + [args.level])
    print(f"Step {args.level} finished. Now run scripts/report.py and look at the results before going on.")


if __name__ == "__main__":
    main()

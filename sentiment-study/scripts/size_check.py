"""Overfitting step 3: does a model a quarter of the size do better on validation?

Same tuned settings and seeds as level 1, only smaller. Uses train and validation clips only.
The rule was fixed before running it: switch every model to the small size only if the average
validation MAE over the six models falls by more than 0.02 (about the spread between seeds).
"""
from pathlib import Path

import numpy as np
import torch
from _common import load_config, load_data, parser, pick_device

from msa.experiments import MUST_HAVE, level_specs, read
from msa.train import train_run, write_json

SMALL, RULE = 65000, 0.02


def main():
    p = parser(__doc__)
    p.add_argument("--only", choices=MUST_HAVE, help="train one model, so several can run side by side")
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg, device, runs = load_config(args), pick_device(), Path(args.runs)
    small = {**cfg, "model": {**cfg["model"], "target_params": SMALL}}
    data, ids = load_data(args, cfg, device), {}
    for spec in level_specs(1, small, read(runs / "tuned.json")):
        if args.only in (None, spec["name"]):
            ids.setdefault(spec["name"], []).append(train_run(spec, small, data, runs / "size_check", device))
    if args.only:
        return
    mae = lambda folder, group: float(np.mean([read(folder / r / "metrics.json")["valid"]["mae"] for r in group]))
    level1 = read(runs / "registry.json")["1"]
    rows = {n: {"normal": mae(runs, level1[n]), "small": mae(runs / "size_check", ids[n])} for n in MUST_HAVE}
    gain = float(np.mean([r["normal"] - r["small"] for r in rows.values()]))
    write_json(runs / "size_check.json", {"small_target_params": SMALL, "rule": RULE, "validation_mae": rows, "run_ids": ids,
                                          "average_gain": gain, "switch_to_small": gain > RULE})
    for n, r in rows.items():
        print(f"{n}: validation MAE {r['normal']:.3f} normal, {r['small']:.3f} small")
    print(f"average gain {gain:+.4f}; switch to the small size: {gain > RULE}")


if __name__ == "__main__":
    main()

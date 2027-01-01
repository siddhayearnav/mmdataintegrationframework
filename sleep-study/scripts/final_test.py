"""Score the test set, once, for every finished model. After this nothing may be trained or tuned."""
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from _common import load_config, load_data, parser
from run_level import ORDER, save_conditions

from sleepfusion.experiments import read
from sleepfusion.train import write_json

WORKER = {}


def start_worker(args, cfg):
    torch.set_num_threads(1)
    data = load_data(args, cfg) if cfg.get("smoke") else load_data(args, cfg, splits=("train", "test"), unlock_test=True)
    WORKER.update(cfg=cfg, test=data["valid" if cfg.get("smoke") else "test"])  # a rehearsal never sees the test set


def job(runs, rid):
    save_conditions(runs, rid, WORKER["test"], "test", WORKER["cfg"])
    print("  scored", rid, flush=True)


def main():
    p = parser(__doc__)
    p.add_argument("--yes-use-the-test-set", action="store_true")
    args = p.parse_args()
    cfg, runs = load_config(args), Path(args.runs)
    done, lock = read(runs / "done.json") or [], runs / "final_test_lock.json"
    if set(ORDER) - set(done):
        sys.exit(f"Finish every step first. Done so far: {done or 'none'}")
    if not args.yes_use_the_test_set:
        sys.exit("The test set may be used once. If every model is final, add --yes-use-the-test-set")
    registry = read(runs / "registry.json")
    ids = [rid for level in ("1", "4", "6") for group in registry[level].values() for rid in group]
    if lock.exists():
        ids = read(lock)["run_ids"]  # an interrupted run may finish the same list, nothing else
    else:
        write_json(lock, {"run_ids": ids, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    with ProcessPoolExecutor(args.workers, mp.get_context("spawn"), start_worker, (args, cfg)) as pool:
        list(pool.map(job, [runs] * len(ids), ids))
    print("Test predictions saved. Run scripts/report.py to build the tables.")


if __name__ == "__main__":
    main()

"""Score the test set, once, for every finished model. After this nothing may be trained or tuned."""
import sys
import time
from pathlib import Path

from _common import load_config, load_data, parser, pick_device
from run_level import save_conditions

from msa.experiments import read
from msa.train import write_json


def main():
    p = parser(__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--yes-use-the-test-set", action="store_true")
    args = p.parse_args()
    cfg, device, runs = load_config(args), pick_device(), Path(args.runs)
    done, lock = read(runs / "done.json") or [], runs / "final_test_lock.json"
    if not {"1", "2", "3"} <= set(done):
        sys.exit(f"The must-have steps 1, 2 and 3 are not finished. Done so far: {done or 'none'}")
    if not args.yes_use_the_test_set:
        sys.exit("The test set may be used once. If every model is final, add --yes-use-the-test-set")
    registry = read(runs / "registry.json")
    ids = [rid for level in ("1", "4", "6") for group in registry.get(level, {}).values() for rid in group]
    if lock.exists():
        ids = read(lock)["run_ids"]  # an interrupted run may finish the same list, nothing else
    else:
        write_json(lock, {"run_ids": ids, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    if cfg.get("smoke"):  # rehearse on validation clips, so the real test set stays unseen
        data = load_data(args, cfg, device)
        data["test"] = data["valid"]
    else:
        data = load_data(args, cfg, device, splits=("train", "test"), unlock_test=True)
    for i, rid in enumerate(ids, 1):
        save_conditions(runs, rid, data, "test", cfg, device)
        print(f"  {i}/{len(ids)} {rid}")
    print("Test predictions saved. Run scripts/report.py to build the tables.")


if __name__ == "__main__":
    main()

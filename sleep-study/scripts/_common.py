import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEVICE = torch.device("cpu")


def parser(text):
    p = argparse.ArgumentParser(description=text)
    p.add_argument("--config", default=str(ROOT / "configs/sleep.yaml"))
    p.add_argument("--data", default=str(ROOT / "data"), help="folder for the dataset")
    p.add_argument("--runs", default=str(ROOT / "runs"), help="folder for logs")
    p.add_argument("--workers", type=int, default=4, help="how many models to train side by side, one CPU core each")
    p.add_argument("--smoke", action="store_true", help="tiny and fast: proves the pipeline works, nothing more")
    return p


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.smoke:
        cfg["smoke"] = True
        cfg["train"].update(max_epochs=2, patience=2)
        cfg["tuning"].update(lr=[0.001], dropout=[0.1], weight_decay=[0.01])
        cfg.update(seeds=[0, 1], bootstrap_samples=200)
        args.runs = str(Path(args.runs).with_name("runs_smoke"))
    return cfg


def load_data(args, cfg, **kwargs):
    from sleepfusion.data import load
    data = load(Path(args.data) / cfg["dataset"], **kwargs)
    if cfg.get("smoke"):
        data = {k: v.subset(range(0, len(v), max(1, len(v) // 200))) for k, v in data.items()}
    return data

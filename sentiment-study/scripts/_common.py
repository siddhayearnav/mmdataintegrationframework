import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def parser(text):
    p = argparse.ArgumentParser(description=text)
    p.add_argument("--config", default=str(ROOT / "configs/mosi.yaml"))
    p.add_argument("--data", default=str(ROOT / "data"), help="folder for the dataset")
    p.add_argument("--runs", default=str(ROOT / "runs"), help="folder for logs; put it on storage that survives a disconnect")
    return p


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    if getattr(args, "smoke", False):  # tiny and fast: proves the pipeline works, says nothing about quality
        cfg["smoke"] = True
        cfg["train"].update(max_epochs=2, patience=2)
        cfg["tuning"].update(lr=[0.001], dropout=[0.1], weight_decay=[0.01])
        cfg.update(seeds=[0, 1], bootstrap_samples=200)
        args.runs = str(Path(args.runs).with_name("runs_smoke"))
    return cfg


def load_data(args, cfg, device, **kwargs):
    from msa.data import load
    data = load(Path(args.data) / cfg["dataset"], cfg, **kwargs)
    if cfg.get("smoke"):
        data = {k: v.subset(range(0, len(v), max(1, len(v) // 64))) for k, v in data.items()}
    return {k: v.to(device) for k, v in data.items()}


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

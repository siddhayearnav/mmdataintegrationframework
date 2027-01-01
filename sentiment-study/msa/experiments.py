"""The list of experiments, in the order they must be done."""
import itertools
import json
from pathlib import Path

from .data import MODES

MAIN = {
    "text": ("concat", ("text",)),
    "audio": ("concat", ("audio",)),
    "video": ("concat", ("video",)),
    "concat": ("concat", MODES),
    "ours": ("attention", MODES),
}
PAIRS = {
    "ours_text_audio": ("attention", ("text", "audio")),
    "ours_text_video": ("attention", ("text", "video")),
    "ours_audio_video": ("attention", ("audio", "video")),
}
# "Ours without attention" tests whether modelling cross-modal relations helps. That is a main question,
# so it gets its own tuning and runs with the must-have models in level 1.
ABLATIONS = {
    "ours_no_attention": {"use_attention": False},
    "ours_no_gate": {"use_gate": False},
    "ours_no_modality_dropout": {"modality_dropout": 0.0},
}
MUST_HAVE = [*MAIN, "ours_no_attention"]


def make_spec(name, seed, cfg, hyper, **extra):
    fusion, modes = {**MAIN, **PAIRS}.get(name, MAIN["ours"])
    spec = {"name": name, "fusion": fusion, "modes": list(modes), "seed": seed,
            "modality_dropout": cfg["model"]["modality_dropout"] if len(modes) > 1 else 0.0, **hyper}
    spec.update(ABLATIONS.get(name, {}))
    spec.update(extra)
    return spec


def default_hyper(cfg):
    return {k: cfg["train"][k] for k in ("lr", "dropout", "weight_decay")}


def tuning_specs(cfg):
    t = cfg["tuning"]
    grid = [dict(zip(("lr", "dropout", "weight_decay"), v))
            for v in itertools.product(t["lr"], t["dropout"], t["weight_decay"])]
    return [make_spec(name, t["seed"], cfg, h, tag="tuning") for name in MUST_HAVE for h in grid]


def tuned_hyper(name, tuned):
    return tuned[name if name in MUST_HAVE else "ours"]  # pairs and the other ablations use the settings tuned for our model


def level_specs(level, cfg, tuned):
    names = {1: MUST_HAVE, 4: PAIRS, 6: [n for n in ABLATIONS if n not in MUST_HAVE]}.get(level, [])
    return [make_spec(n, s, cfg, tuned_hyper(n, tuned)) for n in names for s in cfg["seeds"]]


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None

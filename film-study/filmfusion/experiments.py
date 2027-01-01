"""The list of experiments, in the order they must be done."""
import itertools
import json
from pathlib import Path

from .data import MODES

MAIN = {
    "text": ("concat", ("text",)),
    "image": ("concat", ("image",)),
    "concat": ("concat", MODES),
    "ours": ("attention", MODES),
}
# There are only two modes, so step 4 of the other studies (pairs out of three) does not exist here.
ABLATIONS = {
    "ours_no_attention": {"use_attention": False},
    "ours_no_gate": {"use_gate": False},
    "ours_no_modality_dropout": {"modality_dropout": 0.0},
}
MUST_HAVE = [*MAIN, "ours_no_attention"]


def make_spec(name, seed, cfg, hyper, **extra):
    fusion, modes = MAIN.get(name, MAIN["ours"])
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
    return tuned[name if name in MUST_HAVE else "ours"]  # the other ablations use the settings tuned for our model


def level_specs(level, cfg, tuned):
    names = {1: MUST_HAVE, 6: [n for n in ABLATIONS if n not in MUST_HAVE]}.get(level, [])
    return [make_spec(n, s, cfg, tuned_hyper(n, tuned)) for n in names for s in cfg["seeds"]]


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None

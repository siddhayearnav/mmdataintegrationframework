import itertools

import numpy as np
import pytest
import torch
from conftest import DIMS

from msa.data import MODES
from msa.evaluate import predict
from msa.experiments import ABLATIONS, MAIN, PAIRS, default_hyper, make_spec
from msa.models import build, count_parameters
from msa.train import hide_modes

NAMES = [*MAIN, *PAIRS, *ABLATIONS]


def make(name, cfg):
    torch.manual_seed(0)
    return build(make_spec(name, 0, cfg, default_hyper(cfg)), DIMS, cfg, prior=0.25)[0]


@pytest.mark.parametrize("name", NAMES)
def test_masked_values_never_change_the_answer(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    dirty = valid.subset(range(len(valid)))
    dirty.x = {m: torch.where(valid.mask[m].unsqueeze(-1), v, torch.tensor(1e6)) for m, v in valid.x.items()}
    assert np.array_equal(predict(model, valid), predict(model, dirty))  # padding
    for gone in MODES:
        removed = {gone: np.ones(len(valid), bool)}
        dirty = valid.subset(range(len(valid)))
        dirty.x[gone] = torch.full_like(dirty.x[gone], 1e6)
        assert np.array_equal(predict(model, valid, removed), predict(model, dirty, removed))  # missing mode


@pytest.mark.parametrize("name", NAMES)
def test_runs_with_any_modes_and_gradients_are_finite(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    for k in (0, 1, 2, 3):
        for kept in itertools.combinations(MODES, k):
            mask = {m: valid.mask[m] & (m in kept) for m in MODES}
            out = model(valid.x, mask)
            assert torch.isfinite(out).all()
            if not set(kept) & set(model.modes):
                assert (out == 0.25).all()  # nothing to look at: answer with the training average
            else:
                model.zero_grad()
                out.sum().backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_real_values_do_change_the_answer(cfg, data):
    model, valid = make("ours", cfg), data["valid"]
    for m in MODES:
        other = valid.subset(range(len(valid)))
        other.x[m] = other.x[m] + 1 * other.mask[m].unsqueeze(-1)
        assert not np.allclose(predict(model, valid), predict(model, other))


def test_gate_adds_to_one_and_ignores_missing(cfg, data):
    model, valid = make("ours", cfg).eval(), data["valid"]
    mask = {**valid.mask, "audio": torch.zeros_like(valid.mask["audio"])}
    _, gate = model(valid.x, mask, return_gate=True)
    assert torch.allclose(gate.sum(1), torch.ones(len(valid))) and (gate[:, 1] == 0).all()


def test_models_have_similar_size(cfg):
    cfg["model"]["target_params"] = 260000
    real = {"text": 768, "audio": 5, "video": 20}
    for name in NAMES:
        model, _ = build(make_spec(name, 0, cfg, default_hyper(cfg)), real, cfg)
        assert abs(count_parameters(model) / 260000 - 1) < 0.06, name


def test_modality_dropout_always_leaves_a_mode(data):
    mask = dict(data["train"].mask)
    mask["video"] = mask["video"].clone()
    mask["video"][:10] = False
    out = hide_modes(mask, MODES, 1.0, torch.Generator().manual_seed(0))
    present = torch.stack([out[m].any(1) for m in MODES], 1)
    assert present.any(1).all() and not present[10:].all(1).any()
    assert hide_modes(mask, MODES, 0.0, None) is mask

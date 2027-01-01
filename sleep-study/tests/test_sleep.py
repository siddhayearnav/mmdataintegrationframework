import importlib.util
import itertools
import json

import numpy as np
import pytest
import torch
from conftest import DIMS, ROOT
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

import sleepfusion.train as T
from sleepfusion.data import MODES, assign_people, fit_stats, load, spectrum, window_labels
from sleepfusion.evaluate import average_predictions, base_conditions, expand, predict, removal_plan, shuffle_plan
from sleepfusion.experiments import ABLATIONS, MAIN, PAIRS, default_hyper, make_spec
from sleepfusion.metrics import score
from sleepfusion.models import build, count_parameters
from sleepfusion.stats import holm, paired_bootstrap

NAMES, CPU = [*MAIN, *PAIRS, *ABLATIONS], torch.device("cpu")
PRIOR = np.log([0.3, 0.1, 0.4, 0.05, 0.15]).tolist()


def make(name, cfg, dims=DIMS):
    torch.manual_seed(0)
    return build(make_spec(name, 0, cfg, default_hyper(cfg)), dims, cfg, PRIOR, 5)[0]


# ---------- the model ----------
@pytest.mark.parametrize("name", NAMES)
def test_missing_mode_has_no_effect_and_no_mode_gives_the_training_shares(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    for k in (1, 2, 3):
        for gone in itertools.combinations(MODES, k):
            dirty = valid.subset(range(len(valid)))
            dirty.x = {m: torch.full_like(v, 1e6) if m in gone else v for m, v in dirty.x.items()}
            assert np.array_equal(predict(model, valid, gone), predict(model, dirty, gone))
    assert np.allclose(predict(model, valid, MODES), np.exp(PRIOR), atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_gradients_are_finite_with_any_modes(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    for k in (1, 2, 3):
        for kept in itertools.combinations(MODES, k):
            if set(kept) & set(model.modes):
                model.zero_grad()
                torch.nn.functional.cross_entropy(model(valid.x, {m: valid.mask[m] & (m in kept) for m in MODES}), valid.label).backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_every_mode_can_change_the_answer(cfg, data):
    model, valid = make("ours", cfg), data["valid"]
    for m in MODES:
        other = valid.subset(range(len(valid)))
        other.x[m] = other.x[m] + 1
        assert not np.allclose(predict(model, valid), predict(model, other))


def test_models_have_similar_size(cfg):
    cfg["model"]["target_params"] = 260000
    for name in NAMES:
        assert abs(count_parameters(make(name, cfg, {"eeg": 120, "eog": 60, "emg": 2})) / 260000 - 1) < 0.06, name


@pytest.mark.parametrize("name", NAMES)
def test_same_network_as_the_mosi_study(name, cfg):
    """With one output, this file and the MOSI file must give the same numbers from the same seed."""
    source = ROOT.parent / "sentiment-study/msa/models.py"
    if not source.exists():
        pytest.skip("the MOSI code is not beside this folder")
    module = importlib.util.module_from_spec(spec := importlib.util.spec_from_file_location("mosi_models", source))
    spec.loader.exec_module(module)
    run = make_spec(name, 0, cfg, default_hyper(cfg))
    torch.manual_seed(0)
    x = {m: torch.randn(8, 15, DIMS[m]) for m in MODES}
    mask = {m: torch.rand(8, 1).expand(8, 15) > 0.3 for m in MODES}
    out = []
    for b in (build, module.build):
        torch.manual_seed(1)
        out.append(b(run, DIMS, cfg, 0.25)[0].eval()(x, mask))
    assert torch.equal(*out)


# ---------- the data ----------
def test_people_are_split_once_and_ages_are_spread(cfg):
    ages = {f"{i:02d}": 25 + i for i in range(78)}
    where = assign_people(ages, cfg)
    assert where == assign_people(ages, cfg) and len(where) == 78
    for s in ("train", "valid", "test"):
        mine = [ages[p] for p in where if where[p] == s]
        assert len(mine) == cfg["data"]["people"][s] and abs(np.mean(mine) - np.mean(list(ages.values()))) < 6


def test_window_labels():
    got = window_labels([(0, 6000, "W"), (6000, 60, "1"), (6060, 30, "?"), (6090, 30, "4"), (6120, 30, "R"), (6150, 6000, "W")], 1)
    assert got == {198: 0, 199: 0, 200: 1, 201: 1, 203: 3, 204: 4, 205: 0, 206: 0}


def test_spectrum_finds_the_right_frequency():
    t = np.arange(3000) / 100
    s = spectrum(np.sin(2 * np.pi * 10 * t)[None], 100, 2, 30)
    assert s.shape == (1, 15, 60) and (s[0].argmax(1) == 19).all()  # bin 19 is 10 Hz


def test_stats_use_real_training_steps_only():
    a = {f"{m}_mask": np.array([[True, True], [False, False]]) for m in MODES}
    a.update({m: np.array([[[1.0], [3.0]], [[99.0], [99.0]]]) for m in MODES})
    assert float(fit_stats(a)["eeg"][0]) == 2 and float(fit_stats(a)["eeg"][1]) == 1


def test_test_split_is_locked(tmp_path):
    with pytest.raises(PermissionError):
        load(tmp_path, splits=("train", "test"))


# ---------- scores and tests ----------
def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(3)
    y, p = rng.integers(0, 5, 500), rng.dirichlet(np.ones(5), 500)
    s, c = score(p, y), p.argmax(1)
    assert np.isclose(s["macro_f1"], f1_score(y, c, average="macro")) and np.isclose(s["accuracy"], accuracy_score(y, c))
    assert np.isclose(s["kappa"], cohen_kappa_score(y, c))


def test_bootstrap_equals_a_slow_version_and_behaves():
    rng = np.random.default_rng(0)
    y, who = rng.integers(0, 5, 400), np.repeat(np.arange(10), 40)
    good, bad = (np.eye(5)[np.where(rng.random(400) < q, y, rng.integers(0, 5, 400))] for q in (0.9, 0.3))
    for metric in ("macro_f1", "accuracy"):
        t = paired_bootstrap([good], [bad], y, who, metric, 500)
        assert np.isclose(t["difference"], score(good, y)[metric] - score(bad, y)[metric]) and t["low"] > 0 and t["p"] < 0.01
        assert paired_bootstrap([good], [good], y, who, metric, 200)["p"] == 1
        slow = []
        for draw in np.random.default_rng(0).integers(0, 10, (500, 10)):
            i = np.concatenate([np.flatnonzero(who == g) for g in draw])
            slow.append(score(good[i], y[i])[metric] - score(bad[i], y[i])[metric])
        assert np.isclose(np.quantile(slow, 0.025), t["low"]) and np.isclose(np.quantile(slow, 0.975), t["high"])


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


# ---------- missing and shuffled modes ----------
def test_partial_removal_equals_really_removing_the_signal(cfg, data):
    model, valid = make("ours", cfg), data["valid"]
    full = expand(base_conditions(model, valid, cfg), cfg)
    for key, (name, gone) in removal_plan(len(valid), cfg).items():
        part = valid.subset(range(len(valid)))
        for m in name.split("+"):
            part.mask[m] = part.mask[m] & ~torch.as_tensor(gone).unsqueeze(1)
        assert np.allclose(predict(model, part), full[key], atol=1e-6), key


def test_plans(cfg):
    plan = removal_plan(200, cfg)
    a, b = plan["missing:eeg+eog:0.25"][1], plan["missing:eeg+eog:0.5"][1]
    assert a.sum() == 50 and b.sum() == 100 and (b >= a).all()
    order = shuffle_plan(101, cfg)["shuffled:eog"]["eog"]
    assert sorted(order) == list(range(101)) and (order != np.arange(101)).all()


def test_average_uses_available_modes_only():
    single = {"eeg": np.eye(5)[[0, 0]], "eog": np.eye(5)[[1, 1]], "emg": np.eye(5)[[2, 2]]}
    present = {"eeg": np.array([True, False]), "eog": np.array([True, False]), "emg": np.array([False, False])}
    out = average_predictions(single, present, np.full(5, 0.2))
    assert np.allclose(out[0], [0.5, 0.5, 0, 0, 0]) and np.allclose(out[1], 0.2)


# ---------- training ----------
def test_stopped_run_resumes_to_the_same_result(cfg, data, tmp_path, monkeypatch):
    spec, real, calls = make_spec("ours", 0, cfg, default_hyper(cfg)), T.write_json, []
    rid = T.train_run(spec, cfg, data, tmp_path / "a", CPU)

    def stop_after_two_epochs(path, value):
        real(path, value)
        if str(path).endswith("epochs.json"):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt

    monkeypatch.setattr(T, "write_json", stop_after_two_epochs)
    with pytest.raises(KeyboardInterrupt):
        T.train_run(spec, cfg, data, tmp_path / "b", CPU)
    monkeypatch.setattr(T, "write_json", real)
    T.train_run(spec, cfg, data, tmp_path / "b", CPU)
    a, b = (json.loads((tmp_path / f / rid / "metrics.json").read_text()) for f in "ab")
    assert a["valid"] == b["valid"] and a["epochs"] == b["epochs"]
    model, _ = T.load_run(tmp_path / "a", rid, DIMS, CPU)
    assert np.allclose(predict(model, data["valid"]), np.load(tmp_path / "a" / rid / "valid_predictions.npz")["prediction"])


def test_modality_dropout_always_leaves_a_mode(data):
    mask = data["train"].mask
    out = T.hide_modes(mask, MODES, 1.0, torch.Generator().manual_seed(0))
    before, after = (torch.stack([m[k].any(1) for k in MODES], 1) for m in (mask, out))
    assert (after.any(1) == before.any(1)).all() and not after.all(1).any()

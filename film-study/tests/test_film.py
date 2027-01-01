import importlib.util
import itertools
import json

import numpy as np
import pytest
import torch
from conftest import DIMS, ROOT
from sklearn.metrics import f1_score

import filmfusion.train as T
from filmfusion.data import MODES, fit_stats, load, longest_plot
from filmfusion.evaluate import average_predictions, base_conditions, expand, predict, removal_plan, shuffle_plan
from filmfusion.experiments import ABLATIONS, MAIN, default_hyper, make_spec
from filmfusion.metrics import score
from filmfusion.models import build, count_parameters
from filmfusion.stats import holm, paired_bootstrap

NAMES, CPU = [*MAIN, *ABLATIONS], torch.device("cpu")
PRIOR = np.linspace(-3, 0.5, 23).tolist()


def make(name, cfg, dims=DIMS):
    torch.manual_seed(0)
    return build(make_spec(name, 0, cfg, default_hyper(cfg)), dims, cfg, PRIOR, 23)[0]


# ---------- the model ----------
@pytest.mark.parametrize("name", NAMES)
def test_missing_mode_has_no_effect_and_no_mode_gives_the_usual_shares(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    for k in (1, 2):
        for gone in itertools.combinations(MODES, k):
            dirty = valid.subset(range(len(valid)))
            dirty.x = {m: torch.full_like(v, 1e4) if m in gone else v for m, v in dirty.x.items()}
            assert np.array_equal(predict(model, valid, gone), predict(model, dirty, gone))
    assert np.allclose(predict(model, valid, MODES), 1 / (1 + np.exp(-np.array(PRIOR))), atol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_gradients_are_finite_with_any_modes(name, cfg, data):
    model, valid = make(name, cfg), data["valid"]
    for k in (1, 2):
        for kept in itertools.combinations(MODES, k):
            if set(kept) & set(model.modes):
                model.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(model({m: v.float() for m, v in valid.x.items()}, {m: valid.mask[m] & (m in kept) for m in MODES}), valid.label).backward()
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
        assert abs(count_parameters(make(name, cfg, {"text": 768, "image": 384})) / 260000 - 1) < 0.06, name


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
def test_stats_use_real_steps_only():
    mean, std = fit_stats(np.array([[[1.0], [3.0]], [[99.0], [5.0]]]), np.array([[True, True], [False, True]]))
    assert np.isclose(mean[0], 3) and np.isclose(std[0], np.std([1, 3, 5]))


def test_longest_plot_and_copies():
    from prepare_data import find_copies
    assert longest_plot({"plot": ["short", "a longer one "]}) == "a longer one"
    rng = np.random.default_rng(0)
    posters = rng.integers(0, 255, (5, 8, 8, 3)).repeat(28, 1).repeat(28, 2).astype("u1")
    posters[3] = posters[0]
    long = "a plot that is long enough to be compared with the plot of other films"
    films = [{"id": str(i), "plot": f"{long} number {i}"} for i in range(5)]
    films[4]["plot"] = films[1]["plot"].upper() + "!"
    got = find_copies(films, posters, {"0": "train", "1": "valid", "2": "train", "3": "test", "4": "test"})
    assert got == {"0": "same poster as a film in test", "1": "same plot as a film in test"}


def test_test_split_is_locked(tmp_path):
    with pytest.raises(PermissionError):
        load(tmp_path, splits=("train", "test"))


# ---------- scores and tests ----------
def test_metrics_match_scikit_learn():
    rng = np.random.default_rng(3)
    y, p = rng.random((200, 23)) < 0.2, rng.random((200, 23))
    for a in ("macro", "weighted", "micro", "samples"):
        assert np.isclose(score(p, y)[f"{a}_f1"], f1_score(y, p > 0.5, average=a, zero_division=0))


def test_bootstrap_equals_a_slow_version_and_behaves():
    rng = np.random.default_rng(0)
    y = rng.random((150, 23)) < 0.3
    good, bad = (np.where(rng.random(y.shape) < q, y, rng.random(y.shape) < 0.3).astype(float) for q in (0.9, 0.3))
    names = ("macro_f1", "weighted_f1")
    t = paired_bootstrap([good], [bad], y, names, 400)
    same = paired_bootstrap([good], [good], y, names, 100)
    draw, slow = np.random.default_rng(0), {m: [] for m in names}
    for size in (250, 150):
        for w in draw.multinomial(150, np.full(150, 1 / 150), size):
            i = np.repeat(np.arange(150), w)
            a, b = score(good[i], y[i]), score(bad[i], y[i])
            for m in names:
                slow[m].append(a[m] - b[m])
    for m in names:
        assert np.isclose(t[m]["difference"], score(good, y)[m] - score(bad, y)[m], atol=1e-6) and t[m]["low"] > 0 and t[m]["p"] < 0.01
        assert np.isclose(np.quantile(slow[m], 0.025), t[m]["low"], atol=1e-6) and same[m]["p"] == 1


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
    a, b = plan["missing:text:0.25"][1], plan["missing:text:0.5"][1]
    assert a.sum() == 50 and b.sum() == 100 and (b >= a).all()
    order = shuffle_plan(101, cfg)["shuffled:image"]["image"]
    assert sorted(order) == list(range(101)) and (order != np.arange(101)).all()


def test_average_uses_available_modes_only():
    single, present = {"text": np.full((2, 23), 0.8), "image": np.full((2, 23), 0.2)}, {"text": np.array([True, False]), "image": np.array([True, False])}
    out = average_predictions(single, present, np.full(23, 0.4))
    assert np.allclose(out[0], 0.5) and np.allclose(out[1], 0.4)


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

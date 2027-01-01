import json

import numpy as np
import torch

import msa.train as T
from msa.evaluate import removal_plan, shuffle_plan
from msa.experiments import default_hyper, make_spec

CPU = torch.device("cpu")


def test_stopped_run_resumes_to_the_same_result(cfg, data, tmp_path, monkeypatch):
    spec = make_spec("ours", 0, cfg, default_hyper(cfg))
    rid = T.train_run(spec, cfg, data, tmp_path / "a", CPU)
    real, calls = T.write_json, []

    def stop_after_two_epochs(path, value):
        real(path, value)
        if str(path).endswith("epochs.json"):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt

    monkeypatch.setattr(T, "write_json", stop_after_two_epochs)
    try:
        T.train_run(spec, cfg, data, tmp_path / "b", CPU)
        raise AssertionError("the run was not interrupted")
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(T, "write_json", real)
    T.train_run(spec, cfg, data, tmp_path / "b", CPU)
    a, b = (json.loads((tmp_path / f / rid / "metrics.json").read_text()) for f in "ab")
    assert a["valid"] == b["valid"] and a["epochs"] == b["epochs"]


def test_every_run_saves_what_the_paper_needs(cfg, data, tmp_path):
    rid = T.train_run(make_spec("text", 3, cfg, default_hyper(cfg)), cfg, data, tmp_path, CPU)
    files = {f.name for f in (tmp_path / rid).iterdir()}
    assert {"config.json", "environment.json", "epochs.json", "metrics.json", "best.pt", "valid_predictions.npz"} <= files
    saved = json.loads((tmp_path / rid / "config.json").read_text())
    assert saved["spec"]["seed"] == 3
    model, _ = T.load_run(tmp_path, rid, {m: data["valid"].x[m].shape[-1] for m in data["valid"].x}, CPU)
    stored = np.load(tmp_path / rid / "valid_predictions.npz")["prediction"]
    assert np.allclose(T.predict(model, data["valid"]), stored)


def test_removal_plan_is_nested_and_exact(cfg):
    plan = removal_plan(200, cfg)
    a, b = plan["missing:text+audio:0.25"], plan["missing:text+audio:0.5"]
    assert a["text"].sum() == 50 and b["text"].sum() == 100 and (b["text"] >= a["text"]).all()
    assert plan["missing:video:1"]["video"].all() and set(plan["complete"]) == set()


def test_shuffle_never_returns_a_clip_to_itself(cfg):
    order = shuffle_plan(101, cfg)["shuffled:audio"]["audio"]
    assert sorted(order) == list(range(101)) and (order != np.arange(101)).all()

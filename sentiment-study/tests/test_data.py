import numpy as np
import pytest
from conftest import random_arrays

from msa.data import MODES, Split, fit_stats, load


def test_normalisation_uses_training_steps_only():
    train, other = random_arrays(50, 3), random_arrays(50, 4)
    other = {k: (v + 100 if k in MODES else v) for k, v in other.items()}
    stats = fit_stats(train)
    t = Split(train, stats)
    real = t.x["audio"][t.mask["audio"]]
    assert abs(real.mean()) < 1e-3 and abs(real.std() - 1) < 0.02
    assert Split(other, stats).x["audio"][t.mask["audio"]].mean() > 5  # shifted data stays shifted


def test_padding_is_zero():
    a = random_arrays(20, 5)
    s = Split(a, fit_stats(a))
    for m in MODES:
        assert (s.x[m][~s.mask[m]] == 0).all()


def test_test_split_is_locked(tmp_path, cfg):
    with pytest.raises(PermissionError):
        load(tmp_path, cfg, splits=("train", "test"))


def test_excluded_videos_are_dropped(tmp_path):
    from msa.data import read_arrays
    a = random_arrays(20, 6)
    np.savez(tmp_path / "train.npz", **a)
    kept = read_arrays(tmp_path, "train", ["v6_0"])
    assert "v6_0" not in kept["source_video"] and len(kept["label"]) == 16

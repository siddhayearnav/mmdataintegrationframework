import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from sleepfusion.data import MODES, Split, fit_stats  # noqa: E402

DIMS = {"eeg": 12, "eog": 6, "emg": 2}


@pytest.fixture
def cfg():
    c = yaml.safe_load((ROOT / "configs/sleep.yaml").read_text())
    c["model"]["target_params"] = 20000
    c["train"].update(max_epochs=4, patience=4, batch_size=16)
    return c


def random_arrays(n, seed):
    """Random numbers, used only to test that the code behaves. Never a source of results."""
    rng = np.random.default_rng(seed)
    a = {"label": rng.integers(0, 5, n), "id": np.array([f"{seed}_{i}" for i in range(n)]),
         "person": np.array([f"{seed}{i // 8}" for i in range(n)])}
    for m in MODES:
        a[f"{m}_mask"] = np.repeat(rng.random((n, 1)) > 0.05, 15, 1)
        a[m] = rng.normal(2, 3, (n, 15, DIMS[m])).astype("f4")
    return a


@pytest.fixture
def data():
    torch.set_num_threads(1)
    train, valid = random_arrays(64, 1), random_arrays(40, 2)
    stats = fit_stats(train)
    return {"train": Split(train, stats), "valid": Split(valid, stats)}

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from msa.data import MODES, Split, fit_stats  # noqa: E402

DIMS = {"text": 12, "audio": 5, "video": 7}


@pytest.fixture
def cfg():
    c = yaml.safe_load((ROOT / "configs/mosi.yaml").read_text())
    c["model"]["target_params"] = 20000
    c["train"].update(max_epochs=4, patience=4, batch_size=16)
    return c


def random_arrays(n, seed):
    """Random numbers, used only to test that the code behaves. Never a source of results."""
    rng = np.random.default_rng(seed)
    a = {"label": rng.uniform(-3, 3, n).astype("f4"), "id": np.array([f"v{seed}_{i // 4}$_${i}" for i in range(n)]),
         "source_video": np.array([f"v{seed}_{i // 4}" for i in range(n)]), "raw_text": np.array(["words"] * n)}
    length = rng.integers(3, 50, n)
    for m in MODES:
        a[f"{m}_mask"] = np.arange(50)[None] < length[:, None]
        a[m] = (rng.normal(2, 3, (n, 50, DIMS[m])) * a[f"{m}_mask"][..., None]).astype("f4")
    return a


@pytest.fixture
def data():
    torch.set_num_threads(2)
    train, valid = random_arrays(64, 1), random_arrays(32, 2)
    stats = fit_stats(train)
    return {"train": Split(train, stats), "valid": Split(valid, stats)}

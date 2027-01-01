import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from filmfusion.data import MODES, Split  # noqa: E402

DIMS = {"text": 12, "image": 6}


@pytest.fixture
def cfg():
    c = yaml.safe_load((ROOT / "configs/film.yaml").read_text())
    c["model"]["target_params"] = 20000
    c["train"].update(max_epochs=4, patience=4, batch_size=16)
    return c


def random_split(n, seed):
    """Random numbers, used only to test that the code behaves. Never a source of results."""
    g = torch.Generator().manual_seed(seed)
    mask = {m: (torch.arange(20)[None] < torch.randint(0, 21, (n, 1), generator=g)) for m in MODES}
    x = {m: (torch.randn(n, 20, DIMS[m], generator=g) * mask[m][..., None]).half() for m in MODES}
    return Split(x, mask, (torch.rand(n, 23, generator=g) < 0.3).float(), np.array([f"{seed}_{i}" for i in range(n)]))


@pytest.fixture
def data():
    torch.set_num_threads(1)
    return {"train": random_split(64, 1), "valid": random_split(40, 2)}

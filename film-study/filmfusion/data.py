"""Film plots and posters, turned once into frozen BERT and ViT features, with a mask for each mode.

text    the plot      50 steps of 768 numbers (BERT reads 200 tokens; every 4 neighbours are averaged)
image   the poster    49 steps of 384 numbers (one per square of a 7 x 7 grid, from a vision transformer)
"""
import json
import re
from pathlib import Path

import numpy as np
import torch

MODES = ("text", "image")
SPLITS = ("train", "valid", "test")


def normal(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def longest_plot(record):
    """The dataset's authors use the longest of a film's plot summaries, so this does too."""
    return max(record["plot"], key=len).strip()


def fit_stats(x, mask, chunk=1000):
    """Mean and spread of each feature, from real steps of the TRAINING films only."""
    total = square = 0.0
    count = 0
    for i in range(0, len(x), chunk):
        real = np.asarray(x[i:i + chunk][mask[i:i + chunk]], np.float64)
        total, square, count = total + real.sum(0), square + (real**2).sum(0), count + len(real)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 0))
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def write_split(folder, split, x, mask, label, ids, stats):
    """Standardised features in half precision, so four training runs can share one copy in memory."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for m in MODES:
        mean, std = stats[m]
        out = np.lib.format.open_memmap(folder / f"{split}_{m}.npy", "w+", np.float16, x[m].shape)
        for i in range(0, len(out), 1000):
            z = np.clip((np.asarray(x[m][i:i + 1000], np.float32) - mean) / std, -10, 10)
            out[i:i + 1000] = z * mask[m][i:i + 1000][..., None]
        out.flush()
    np.savez(folder / f"{split}.npz", label=label.astype(np.float32), id=np.asarray(ids), **{f"{m}_mask": mask[m] for m in MODES})


class Split:
    def __init__(self, x, mask, label, ids):
        self.x, self.mask, self.label, self.id = x, mask, label, ids

    def __len__(self):
        return len(self.label)

    def subset(self, index):
        index = np.asarray(index)
        t = torch.as_tensor(index)
        return Split({m: v[t] for m, v in self.x.items()}, {m: v[t] for m, v in self.mask.items()}, self.label[t], self.id[index])


def load(data_dir, splits=("train", "valid"), unlock_test=False):
    if "test" in splits and not unlock_test:
        raise PermissionError("The test split is locked. Only scripts/final_test.py may open it.")
    out = {}
    for s in splits:
        with np.load(Path(data_dir) / f"{s}.npz") as f:
            rest = {k: f[k] for k in f.files}
        x = {m: torch.from_numpy(np.load(Path(data_dir) / f"{s}_{m}.npy", mmap_mode="c")) for m in MODES}
        out[s] = Split(x, {m: torch.from_numpy(rest[f"{m}_mask"]) for m in MODES}, torch.from_numpy(rest["label"]), rest["id"])
    return out


def genre_names(data_dir):
    return json.loads((Path(data_dir) / "genres.json").read_text())

"""Load the dataset, clean it, and decide which time steps and modes the model may see.

One idea does most of the work here: every mode has a mask that says which time steps are real.
Padding is masked out. A missing mode is simply a mode whose mask is empty.
"""
import csv
import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch

MODES = ("text", "audio", "video")
SPLITS = ("train", "valid", "test")


class SafeUnpickler(pickle.Unpickler):
    """Pickle files can run code when opened. This reader accepts plain NumPy arrays only."""

    ALLOWED = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in self.ALLOWED:
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:  # numpy 1 and 2 use different internal names
                swap = ("numpy.core", "numpy._core") if "numpy._core" not in module else ("numpy._core", "numpy.core")
                return super().find_class(module.replace(*swap), name)
        raise pickle.UnpicklingError(f"Refused to load {module}.{name} from the data file")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(raw_dir, out_dir, cfg):
    """Turn the downloaded file into one small file per split, with masks."""
    raw = Path(raw_dir) / cfg["source"]["feature_file"]
    found = sha256(raw)
    if found != cfg["source"]["feature_sha256"]:
        raise ValueError(f"{raw} is not the expected file (checksum {found}). Download it again.")
    with open(raw, "rb") as f:
        data = SafeUnpickler(f).load()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        part = data[split]
        arrays = {
            "text": np.asarray(part["text"], np.float32),
            "audio": np.nan_to_num(np.asarray(part["audio"], np.float32), nan=0, posinf=0, neginf=0),
            "video": np.nan_to_num(np.asarray(part["vision"], np.float32), nan=0, posinf=0, neginf=0),
            # BERT gives padding a non-zero vector, so the text mask must come from BERT's own mask.
            "text_mask": np.asarray(part["text_bert"])[:, 1] > 0,
            "label": np.asarray(part["regression_labels"], np.float32).ravel(),
            "id": np.array([str(i) for i in part["id"]]),
            "source_video": np.array([str(i).split("$_$")[0] for i in part["id"]]),
            "raw_text": np.array([str(t) for t in part["raw_text"]]),
        }
        for mode in ("audio", "video"):  # these are padded with zeros
            arrays[f"{mode}_mask"] = (arrays[mode] != 0).any(-1)
        np.savez(out_dir / f"{split}.npz", **arrays)


class Split:
    """One split held in memory. Features are already standardised."""

    def __init__(self, arrays, stats):
        self.label = torch.from_numpy(arrays["label"])
        self.id, self.source_video, self.raw_text = arrays["id"], arrays["source_video"], arrays["raw_text"]
        self.mask = {m: torch.from_numpy(arrays[f"{m}_mask"]) for m in MODES}
        self.x = {}
        for m in MODES:
            mean, std = stats[m]
            x = (torch.from_numpy(arrays[m]).float() - mean) / std
            self.x[m] = x.clamp(-10, 10) * self.mask[m].unsqueeze(-1)

    def __len__(self):
        return len(self.label)

    def to(self, device):
        self.label = self.label.to(device)
        self.x = {m: v.to(device) for m, v in self.x.items()}
        self.mask = {m: v.to(device) for m, v in self.mask.items()}
        return self

    def subset(self, index):
        new = object.__new__(Split)
        index = np.asarray(index)
        t = torch.as_tensor(index, device=self.label.device)
        new.label = self.label[t]
        new.id, new.source_video, new.raw_text = self.id[index], self.source_video[index], self.raw_text[index]
        new.x = {m: v[t] for m, v in self.x.items()}
        new.mask = {m: v[t] for m, v in self.mask.items()}
        return new


def read_arrays(data_dir, split, exclude=()):
    with np.load(Path(data_dir) / f"{split}.npz") as f:
        arrays = {k: f[k] for k in f.files}
    if len(exclude):
        keep = ~np.isin(arrays["source_video"], list(exclude))
        arrays = {k: v[keep] for k, v in arrays.items()}
    return arrays


def fit_stats(train_arrays):
    """Mean and spread of each feature, from real time steps of the TRAINING split only."""
    stats = {}
    for m in MODES:
        real = train_arrays[m][train_arrays[f"{m}_mask"]].astype(np.float64)
        std = real.std(0)
        std[std < 1e-6] = 1.0
        stats[m] = (torch.tensor(real.mean(0), dtype=torch.float32), torch.tensor(std, dtype=torch.float32))
    return stats


def load(data_dir, cfg, splits=("train", "valid"), unlock_test=False):
    if "test" in splits and not unlock_test:
        raise PermissionError("The test split is locked. Only scripts/final_test.py may open it.")
    train = read_arrays(data_dir, "train", cfg["exclude_train_videos"])
    stats = fit_stats(train)
    return {s: Split(train if s == "train" else read_arrays(data_dir, s), stats) for s in splits}


def read_label_file(path):
    with open(path, encoding="utf-8-sig") as f:
        return {f"{r['video_id']}$_${r['clip_id']}": r for r in csv.DictReader(f)}

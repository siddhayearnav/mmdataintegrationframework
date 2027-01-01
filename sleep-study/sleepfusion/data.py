"""Turn the raw sleep recordings into 30-second windows with three modes and a mask for each.

eeg  brain waves, 2 channels   power at 60 frequencies per channel, every 2 seconds
eog  eye movement              power at 60 frequencies, every 2 seconds
emg  chin muscle activity      recorded once per second, so 2 values every 2 seconds
"""
import hashlib
import re
from pathlib import Path

import numpy as np
import torch

MODES = ("eeg", "eog", "emg")
CHANNELS = {"eeg": ("EEG Fpz-Cz", "EEG Pz-Oz"), "eog": ("EOG horizontal",), "emg": ("EMG submental",)}
SPLITS = ("train", "valid", "test")
STAGES = ("Wake", "N1", "N2", "N3", "REM")
STAGE_OF = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4}  # stages 3 and 4 are joined, as in current scoring rules
WINDOW = 30


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assign_people(ages, cfg):
    """Split PEOPLE, not windows. Sort by age, cut into blocks, and draw from each block at random."""
    want, rng = cfg["data"]["people"], np.random.default_rng(cfg["data"]["split_seed"])
    people = sorted(ages, key=lambda p: (ages[p], p))
    blocks = np.array_split(np.array(people), want["valid"])
    extra = set(rng.permutation(len(blocks))[: want["test"] - len(blocks)].tolist())
    out = {}
    for i, block in enumerate(blocks):
        order = rng.permutation(block)
        n_test = 2 if i in extra else 1
        for j, person in enumerate(order):
            out[str(person)] = "valid" if j == 0 else "test" if j <= n_test else "train"
    if any(sum(v == s for v in out.values()) != want[s] for s in SPLITS):
        raise ValueError("The split sizes in the config do not add up")
    return out


def read_stages(path):
    """(start second, length, code) for every scored stretch of the night."""
    import pyedflib
    with pyedflib.EdfReader(str(path)) as f:
        start, length, text = f.readAnnotations()
    return [(float(a), float(d), t.replace("Sleep stage ", "")) for a, d, t in zip(start, length, text)]


def window_labels(stretches, margin_minutes):
    """{window number: stage}. Unscored time and movement time are left out."""
    asleep = [(a, a + d) for a, d, t in stretches if t in STAGE_OF and t != "W"]
    low, high = asleep[0][0] - 60 * margin_minutes, asleep[-1][1] + 60 * margin_minutes
    labels = {}
    for a, d, t in stretches:
        if t not in STAGE_OF:
            continue
        if a % WINDOW or d % WINDOW:
            raise ValueError("A scored stretch does not line up with the 30-second windows")
        for k in range(int(a // WINDOW), int((a + d) // WINDOW)):
            if low <= k * WINDOW < high:
                labels[k] = STAGE_OF[t]
    return labels


def spectrum(x, rate, step, max_hz):
    """windows x samples -> windows x steps x frequencies: log power, so quiet and loud nights are comparable."""
    n = int(rate * step)
    x = x.reshape(len(x), -1, n)
    x = (x - x.mean(-1, keepdims=True)) * np.hanning(n)
    power = np.abs(np.fft.rfft(x, axis=-1)) ** 2 / n
    freq = np.fft.rfftfreq(n, 1 / rate)
    return np.log10(power[..., (freq > 0) & (freq <= max_hz)] + 1e-3).astype(np.float32)


def read_night(psg, hypnogram, cfg):
    import pyedflib
    d = cfg["data"]
    labels = window_labels(read_stages(hypnogram), d["wake_margin_minutes"])
    out = {}
    with pyedflib.EdfReader(str(psg)) as f:
        names = f.getSignalLabels()
        raw = {}
        for mode, channels in CHANNELS.items():
            for c in channels:
                i = names.index(c)
                rate = int(f.getSampleFrequency(i))
                x = f.readSignal(i)
                n = len(x) // (rate * WINDOW)
                raw[mode, c] = (rate, x[: n * rate * WINDOW].reshape(n, -1))
    keep = np.array(sorted(k for k in labels if k < min(len(v) for _, v in raw.values())))
    for mode, channels in CHANNELS.items():
        parts, live = [], np.zeros(len(keep), bool)
        for c in channels:
            rate, x = raw[mode, c]
            x = x[keep]
            live |= x.std(1) > 0  # a perfectly flat line means the sensor was off
            if mode == "emg":
                parts.append(x.reshape(len(x), -1, rate * d["step_seconds"]).astype(np.float32))
            else:
                parts.append(spectrum(x, rate, d["step_seconds"], d["max_hz"]))
        out[mode] = np.concatenate(parts, -1)
        out[f"{mode}_mask"] = np.repeat(live[:, None], out[mode].shape[1], 1)
    out["label"] = np.array([labels[k] for k in keep], np.int64)
    out["window"] = keep
    return out


def prepare(files, ages, out_dir, cfg):
    """files: {person: (psg, hypnogram)}. Writes one file per split."""
    where, out_dir = assign_people(ages, cfg), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        limit, parts = cfg["data"]["windows_per_person"][split], []
        for person in sorted(p for p in where if where[p] == split):
            night = read_night(*files[person], cfg)
            n = len(night["label"])
            if limit and n > limit:
                pick = np.sort(np.random.default_rng([cfg["data"]["split_seed"], int(person)]).choice(n, limit, replace=False))
                night = {k: v[pick] for k, v in night.items()}
            n = len(night["label"])
            night["person"] = np.array([person] * n)
            name = re.match(r"SC4\d{3}", Path(files[person][0]).name).group()
            night["id"] = np.array([f"{name}_{k}" for k in night["window"]])
            parts.append(night)
        np.savez(out_dir / f"{split}.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    return where


class Split:
    """One split held in memory. Features are already standardised."""

    def __init__(self, arrays, stats):
        self.label = torch.from_numpy(arrays["label"])
        self.id, self.person = arrays["id"], arrays["person"]
        self.mask = {m: torch.from_numpy(arrays[f"{m}_mask"]) for m in MODES}
        self.x = {}
        for m in MODES:
            mean, std = stats[m]
            self.x[m] = ((torch.from_numpy(arrays[m]).float() - mean) / std).clamp(-10, 10) * self.mask[m].unsqueeze(-1)

    def __len__(self):
        return len(self.label)

    def subset(self, index):
        new, index = object.__new__(Split), np.asarray(index)
        t = torch.as_tensor(index)
        new.label, new.id, new.person = self.label[t], self.id[index], self.person[index]
        new.x = {m: v[t] for m, v in self.x.items()}
        new.mask = {m: v[t] for m, v in self.mask.items()}
        return new


def read_arrays(data_dir, split):
    with np.load(Path(data_dir) / f"{split}.npz") as f:
        return {k: f[k] for k in f.files}


def fit_stats(train_arrays):
    """Mean and spread of each feature, from the TRAINING people only."""
    stats = {}
    for m in MODES:
        real = train_arrays[m][train_arrays[f"{m}_mask"]].astype(np.float64)
        std = real.std(0)
        std[std < 1e-6] = 1.0
        stats[m] = (torch.tensor(real.mean(0), dtype=torch.float32), torch.tensor(std, dtype=torch.float32))
    return stats


def load(data_dir, splits=("train", "valid"), unlock_test=False):
    if "test" in splits and not unlock_test:
        raise PermissionError("The test split is locked. Only scripts/final_test.py may open it.")
    train = read_arrays(data_dir, "train")
    stats = fit_stats(train)
    return {s: Split(train if s == "train" else read_arrays(data_dir, s), stats) for s in splits}

"""Train one model. Saves after every epoch, so a stopped run carries on where it left off."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import MODES
from .evaluate import predict
from .metrics import score
from .models import build, count_parameters


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)  # a crash can't leave a half-written file


def save_torch(path, value):
    tmp = str(path) + ".tmp"
    torch.save(value, tmp)
    os.replace(tmp, path)


def environment(device):
    import scipy
    import sklearn
    return {
        "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "platform": platform.platform(),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else f"cpu ({os.cpu_count()} cores)",
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "code_sha256": code_hash(),
    }


def code_hash():
    """One fingerprint for all code in msa/, so a log can be matched to the code that made it."""
    digest = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(f.name.encode() + f.read_bytes())
    return digest.hexdigest()


def run_id(spec, cfg):
    """Same settings, same name. Any change that affects training gives a new name."""
    affects_training = {k: cfg.get(k) for k in ("dataset", "source", "exclude_train_videos", "model", "train", "smoke")}
    settings = json.dumps([spec, affects_training], sort_keys=True)
    return f"{cfg['dataset']}-{spec['name']}-s{spec['seed']}-{hashlib.sha256(settings.encode()).hexdigest()[:8]}"


def hide_modes(mask, modes, p, generator):
    """Modality dropout: with chance p, hide one or two modes of a clip, never all it has."""
    if p <= 0 or len(modes) < 2:
        return mask
    present = torch.stack([mask[m].any(1) for m in modes], 1).cpu()
    n, k = present.shape
    chosen = torch.rand(n, generator=generator) < p
    how_many = torch.randint(1, k, (n, 1), generator=generator)
    rank = torch.rand(n, k, generator=generator).argsort(1).argsort(1)
    drop = (rank < how_many) & chosen.unsqueeze(1)
    drop &= (present & ~drop).any(1, keepdim=True)  # keep the clip whole if nothing would be left
    out = dict(mask)
    for i, m in enumerate(modes):
        out[m] = mask[m] & ~drop[:, i].to(mask[m].device).unsqueeze(1)
    return out


def diagnose(epochs, baseline):
    """A plain-words reading of the loss curves. baseline = validation MAE of always guessing the average."""
    best = min(epochs, key=lambda e: e["valid_mae"])
    last, notes = epochs[-1], []
    if last["valid_mae"] > 1.02 * best["valid_mae"] and last["train_mae"] < best["train_mae"]:
        notes.append("overfitting after the best epoch: validation got worse while training improved")
    if best["valid_mae"] > 0.95 * baseline and best["train_mae"] > 0.95 * baseline:
        notes.append("underfitting: training and validation are both close to always guessing the average")
    return notes or ["no clear overfitting or underfitting"]


def train_run(spec, cfg, data, out_root, device, log=print):
    """spec: name, fusion, modes, seed, lr, dropout, weight_decay, modality_dropout and optional switches."""
    rid = run_id(spec, cfg)
    folder = Path(out_root) / rid
    if (folder / "metrics.json").exists():
        return rid
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "config.json", {"run_id": rid, "spec": spec, "config": cfg})
    write_json(folder / "environment.json", environment(device))

    train, valid = data["train"], data["valid"]
    label = train.label
    if spec.get("shuffle_labels"):  # correctness check only
        order = np.random.default_rng(spec["seed"]).permutation(len(train))
        label = label[torch.as_tensor(order, device=label.device)]
    prior = float(label.mean())
    baseline = float((valid.label - prior).abs().mean())
    in_dims = {m: train.x[m].shape[-1] for m in MODES}
    torch.manual_seed(spec["seed"])
    model, width = build(spec, in_dims, cfg, prior)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=spec["weight_decay"])
    t, epochs, best, bad = cfg["train"], [], float("inf"), 0
    last = folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        epochs, best, bad = state["epochs"], state["best"], state["bad"]
        log(f"  resuming {rid} after epoch {len(epochs)}")

    while len(epochs) < t["max_epochs"] and bad < t["patience"]:
        # Every random choice in an epoch depends only on the seed and the epoch number,
        # so a resumed run makes the same choices as one that never stopped.
        epoch_seed = spec["seed"] * 100003 + len(epochs)
        torch.manual_seed(epoch_seed)
        gen = torch.Generator().manual_seed(epoch_seed)
        model.train()
        start, losses = time.perf_counter(), []
        for index in torch.randperm(len(train), generator=gen).split(t["batch_size"]):
            index = index.to(device)
            mask = hide_modes({m: train.mask[m][index] for m in MODES}, spec["modes"], spec["modality_dropout"], gen)
            loss = (model({m: train.x[m][index] for m in MODES}, mask) - label[index]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            losses.append(loss.detach() * len(index))
        total = float(torch.stack(losses).sum()) / len(train)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        valid_mae = float(np.abs(predict(model, valid) - valid.label.cpu().numpy()).mean())
        train_mae = float(np.abs(predict(model, train) - label.cpu().numpy()).mean())
        if not np.isfinite([total, valid_mae]).all():
            raise RuntimeError(f"{rid}: the loss is not a number at epoch {len(epochs) + 1}")
        # train_loss is measured during training (dropout on); the MAEs are measured with it off.
        # The loss IS the MAE, so valid_loss and valid_mae are the same number.
        epochs.append({"epoch": len(epochs) + 1, "train_loss": total, "train_mae": train_mae,
                       "valid_loss": valid_mae, "valid_mae": valid_mae, "seconds": seconds})
        if valid_mae < best:
            best, bad = valid_mae, 0
            save_torch(folder / "best.pt", {"model": model.state_dict(), "epoch": len(epochs)})
        else:
            bad += 1
        save_torch(last, {"model": model.state_dict(), "optimizer": opt.state_dict(),
                          "epochs": epochs, "best": best, "bad": bad})
        write_json(folder / "epochs.json", epochs)

    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"])
    valid_pred, train_pred = predict(model, valid), predict(model, train)
    np.savez(folder / "valid_predictions.npz", id=valid.id, prediction=valid_pred, label=valid.label.cpu().numpy())
    result = {
        "run_id": rid, "best_epoch": min(epochs, key=lambda e: e["valid_mae"])["epoch"], "epochs": len(epochs),
        "valid": score(valid_pred, valid.label.cpu().numpy()), "train": score(train_pred, label.cpu().numpy()),
        "baseline_valid_mae": baseline, "train_label_mean": prior, "parameters": count_parameters(model),
        "width": width, "train_seconds": sum(e["seconds"] for e in epochs), "diagnosis": diagnose(epochs, baseline),
    }
    write_json(folder / "metrics.json", result)
    last.unlink()  # finished: only the best checkpoint is needed from here on
    log(f"  {rid}: validation MAE {result['valid']['mae']:.3f} at epoch {result['best_epoch']}")
    return rid


def load_run(out_root, rid, in_dims, device):
    """Rebuild a finished model from its saved config and best checkpoint."""
    folder = Path(out_root) / rid
    saved = json.loads((folder / "config.json").read_text())
    model, _ = build(saved["spec"], in_dims, saved["config"])
    model.load_state_dict(torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"])
    return model.to(device).eval(), saved

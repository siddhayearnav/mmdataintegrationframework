"""Turn the MM-IMDb archive into frozen features. Every film is read once; no label is used here.

  python scripts/prepare_data.py --archive mmimdb.tar.gz --data data
"""
import io
import json
import pickle
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from _common import load_config, parser

from filmfusion.data import SPLITS, fit_stats, longest_plot, normal, write_split

SIZE = 224


def read_archive(path, out):
    """Plots, genres and posters shrunk to 224 x 224, saved so a stopped run need not read 8 GB again."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # a few posters are 100-megapixel scans
    films, posters, split = {}, {}, None
    pixels = np.lib.format.open_memmap(out / "posters.npy", "w+", np.uint8, (30000, SIZE, SIZE, 3))  # on disk, not in memory
    with tarfile.open(path, "r|gz") as tar:  # a stream: nothing is unpacked to disk
        for item in tar:
            name = Path(item.name)
            if not item.isfile() or name.name.startswith("."):
                continue
            if name.name == "split.json":
                split = json.load(tar.extractfile(item))
            elif name.suffix == ".json" and re.fullmatch(r"\d+", name.stem):
                record = json.load(tar.extractfile(item))
                films[name.stem] = {k: record.get(k) for k in ("title", "genres", "plot")}
            elif name.suffix in (".jpeg", ".jpg"):
                picture = Image.open(io.BytesIO(tar.extractfile(item).read()))
                picture.draft("RGB", (2 * SIZE, 2 * SIZE))  # JPEG can be opened small: fast, and safe for huge scans
                picture = picture.convert("RGB")
                pixels[len(posters)] = np.asarray(picture.resize((SIZE, SIZE), Image.BICUBIC))  # squeezed, so no edge is lost
                posters[name.stem] = len(posters)
    ids = sorted(i for i in films if i in posters and films[i].get("plot") and films[i].get("genres"))
    pixels.flush()
    rows = [{"id": i, "title": films[i].get("title"), "genres": films[i]["genres"], "plot": longest_plot(films[i]), "poster": posters[i]} for i in ids]
    (out / "films.json").write_text(json.dumps({"films": rows, "split": split, "read": len(films), "posters": len(posters)}))


def load_old_weights(path):
    """The BERT file predates PyTorch's safe loader. Such files can run code when opened, so this accepts tensors only."""
    import types

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict") or (module == "torch" and name.endswith("Storage")) \
                    or (module == "torch._utils" and name.startswith("_rebuild_tensor")):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Refused to load {module}.{name}")

    safe = types.ModuleType("safe_pickle")
    safe.Unpickler, safe.load, safe.loads = Safe, lambda f, **k: Safe(f, **k).load(), lambda b, **k: Safe(io.BytesIO(b), **k).load()
    return torch.load(path, pickle_module=safe, weights_only=False, map_location="cpu")


def text_features(plots, weights, steps, batch=32):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    tokenizer = BertTokenizerFast(str(weights / "bert-base-uncased-vocab.txt"), do_lower_case=True)
    model = BertModel(BertConfig(), add_pooling_layer=False)
    state = {k.removeprefix("bert.").replace("gamma", "weight").replace("beta", "bias"): v
             for k, v in load_old_weights(weights / "bert-base-uncased-pytorch_model.bin").items()}
    missing, _ = model.load_state_dict(state, strict=False)
    if [m for m in missing if "position_ids" not in m and "token_type_ids" not in m]:
        raise ValueError(f"BERT weights are incomplete: {missing}")
    model.eval()
    x, mask = np.zeros((len(plots), steps, 768), np.float16), np.zeros((len(plots), steps), bool)
    order = np.argsort([len(p) for p in plots])  # similar lengths together, so little time goes into padding
    with torch.inference_mode():
        for i in range(0, len(plots), batch):
            rows = order[i:i + batch]
            t = tokenizer([plots[r] for r in rows], truncation=True, max_length=4 * steps, padding=True, pad_to_multiple_of=4, return_tensors="pt")
            h, real = model(**t).last_hidden_state, t["attention_mask"].float()
            n = h.shape[1] // 4
            real = real.view(len(rows), n, 4)
            pooled = (h.view(len(rows), n, 4, -1) * real[..., None]).sum(2) / real.sum(2, keepdim=True).clamp(min=1)
            x[rows, :n], mask[rows, :n] = pooled.numpy(), (real.sum(2) > 0).numpy()
            if i // batch % 100 == 0:
                print(f"  plots {i}/{len(plots)}", flush=True)
    return x, mask


def image_features(posters, place, weights, batch=32):
    import timm
    model = timm.create_model("vit_small_patch32_224.augreg_in21k", pretrained=False, num_classes=0)
    model.load_pretrained(str(next(weights.glob("S_32-*.npz"))))
    model.eval()
    x = np.zeros((len(place), 49, 384), np.float16)
    with torch.inference_mode():
        for i in range(0, len(place), batch):
            p = torch.from_numpy(np.stack([posters[j] for j in place[i:i + batch]])).permute(0, 3, 1, 2).float() / 127.5 - 1
            x[i:i + batch] = model.forward_features(p)[:, 1:].numpy()  # drop the summary token, keep the 49 squares
            if i // batch % 100 == 0:
                print(f"  posters {i}/{len(place)}", flush=True)
    return x, np.ones(x.shape[:2], bool)


def find_copies(films, posters, where):
    """Films in different splits with the same plot or the same poster. Returns {film: reason} to leave out of training
    (or of validation, when the twin is in the test set), so no test film changes and the official test set stays whole."""
    groups = defaultdict(list)
    for i, f in enumerate(films):
        text = normal(f["plot"])
        if len(text) > 40:
            groups["plot", text].append(i)
        small = posters[f.get("poster", i)].reshape(8, 28, 8, 28, 3).mean((1, 3)).round(-1)  # survives a new JPEG of the same picture
        if small.std() > 5:
            groups["poster", small.tobytes()].append(i)
    rank, out = {"train": 0, "valid": 1, "test": 2}, {}
    for (kind, _), members in groups.items():
        top = max(rank[where[films[i]["id"]]] for i in members)
        for i in members:
            if rank[where[films[i]["id"]]] < top:
                out[films[i]["id"]] = f"same {kind} as a film in {SPLITS[top]}"
    return out


def main():
    p = parser(__doc__)
    p.add_argument("--archive", required=True)
    p.add_argument("--weights", required=True, help="folder with the BERT and ViT weight files")
    args = p.parse_args()
    cfg, out = load_config(args), Path(args.data) / "cache"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "films.json").exists():
        read_archive(args.archive, out)
    saved, posters = json.loads((out / "films.json").read_text()), np.load(out / "posters.npy", mmap_mode="r")
    films, weights = saved["films"], Path(args.weights)
    place = np.array([f["poster"] for f in films])  # where each film's poster sits in the file
    print(f"{saved['read']} films and {saved['posters']} posters read, {len(films)} complete")
    if not (out / "image.npy").exists():
        np.save(out / "image.npy", image_features(posters, place, weights)[0])
    if not (out / "text.npy").exists():
        x, mask = text_features([f["plot"] for f in films], weights, cfg["data"]["text_steps"])
        np.save(out / "text_mask.npy", mask)
        np.save(out / "text.npy", x)

    names = {"train": "train", "valid": "dev", "test": "test"}
    where = {str(i): s for s in SPLITS for i in saved["split"][names[s]]}
    keep = [i for i, f in enumerate(films) if f["id"] in where]
    films, index = [films[i] for i in keep], np.array(keep)
    copies = find_copies(films, posters, where)
    genres = [g for g, _ in Counter(g for f in films for g in f["genres"]).most_common(cfg["data"]["genres"])]
    folder = Path(args.data) / cfg["dataset"]
    x = {"text": np.load(out / "text.npy", mmap_mode="r"), "image": np.load(out / "image.npy", mmap_mode="r")}
    mask = {"text": np.load(out / "text_mask.npy"), "image": np.ones((len(x["image"]), cfg["data"]["image_steps"]), bool)}
    stats, sizes = None, {}
    for s in SPLITS:
        rows = [j for j, f in enumerate(films) if where[f["id"]] == s and f["id"] not in copies]
        real = index[rows]
        part, m = {k: v[real] for k, v in x.items()}, {k: v[real] for k, v in mask.items()}
        stats = stats or {k: fit_stats(part[k], m[k]) for k in part}  # the first split is train
        label = np.array([[g in films[j]["genres"] for g in genres] for j in rows], np.float32)
        write_split(folder, s, part, m, label, [films[j]["id"] for j in rows], stats)
        sizes[s] = len(rows)
    (folder / "genres.json").write_text(json.dumps(genres))
    (folder / "left_out.json").write_text(json.dumps(copies, indent=2))
    print("Films:", sizes, "| left out as copies:", Counter(copies.values()), "| genres:", ", ".join(genres))


if __name__ == "__main__":
    main()

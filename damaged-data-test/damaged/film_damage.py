"""Real damage to plots and posters, then the same frozen encoders as in the film study. Usage: python -m damaged.film_damage read | encode"""

import sys
import json

import damaged  # noqa: F401  makes filmfusion and the film study's prepare_data importable

sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
import torch
import prepare_data as P
from filmfusion.data import fit_stats

C, W, OUT = Path("film/cache"), Path("film/weights"), Path("film/ready")
GRID = 224
SEEN = {"text": ("typos", "lost"), "image": ("noise", "blur")}
UNSEEN = {"text": ("wrong", "cut", "leak"), "image": ("covered", "faded", "blend")}
LETTERS = np.array(list("abcdefghijklmnopqrstuvwxyz"))


def mix(lo, hi, s):
    return lo * (hi / lo) ** s


def hurt_text(words, kind, s, g, vocab, other):
    n = len(words)
    if kind == "typos":
        c = list(" ".join(words))
        hit = np.where(g.random(len(c)) < mix(0.02, 0.3, s))[0]
        for i in hit:
            c[i] = "" if g.random() < 0.5 else str(g.choice(LETTERS))
        return "".join(c)
    if kind == "lost":
        w = [x for x, u in zip(words, g.random(n)) if u >= mix(0.1, 0.9, s)]
        return " ".join(w or words[:1])
    if kind == "wrong":
        swap = g.random(n) < mix(0.1, 0.9, s)
        r = g.integers(0, len(vocab), n)
        return " ".join(vocab[r[i]] if swap[i] else words[i] for i in range(n))
    if kind == "cut":
        return " ".join(words[: max(1, int(n * mix(0.6, 0.05, s)))])
    if kind == "leak":
        k = int(n * mix(0.3, 1, s))
        a = int(g.integers(0, n - k + 1))
        return " ".join(words[:a] + (other * (k // max(1, len(other)) + 1))[:k] + words[a + k :])


def hurt_image(p, kind, s, g, other):
    x = p.astype(np.float32)
    if kind == "noise":
        x = x + g.normal(0, mix(20, 200, s), x.shape)
    elif kind == "blur":
        t = torch.from_numpy(x).permute(2, 0, 1)[None]
        k = int(mix(80, 7, s))
        t = torch.nn.functional.interpolate(t, (k, k), mode="area")
        x = torch.nn.functional.interpolate(t, (GRID, GRID), mode="bilinear")[0].permute(1, 2, 0).numpy()
    elif kind == "covered":
        side = int(GRID * np.sqrt(mix(0.2, 0.9, s)))
        a, b = g.integers(0, GRID - side + 1, 2)
        x[a : a + side, b : b + side] = g.integers(0, 256, 3)
    elif kind == "faded":
        x = 235 + (x - 235) * mix(0.6, 0.05, s)
    elif kind == "blend":
        a = mix(0.3, 1, s)
        x = (1 - a) * x + a * other
    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    saved, posters = json.loads((C / "films.json").read_text()), np.load(C / "posters.npy", mmap_mode="r")
    films = saved["films"]
    split = saved["split"]
    where = {str(i): s for s, n in (("train", "train"), ("valid", "dev"), ("test", "test")) for i in split[n]}
    films = [f for f in films if f["id"] in where]
    copies = P.find_copies(films, posters, where)
    from collections import Counter

    genres = [a for a, _ in Counter(q for f in films for q in f["genres"]).most_common(23)]
    keep = {s: [f for f in films if where[f["id"]] == s and f["id"] not in copies] for s in ("train", "valid")}
    print({s: len(v) for s, v in keep.items()}, "left out", Counter(copies.values()), flush=True)
    OUT.mkdir(exist_ok=True)
    vocab = sorted({w for f in keep["train"][:4000] for w in f["plot"].split()[:200]})
    torch.set_num_threads(4)
    stats = {}
    jobs = [
        ("train", "clean", None, None),
        ("valid", "clean", None, None),
        ("valid", "new", UNSEEN, None),
        ("valid", "severe", UNSEEN, 1.0),
        ("valid", "trained", SEEN, None),
        ("train", "trained", SEEN, None),
    ]
    import time

    for j, (s, name, kinds, level) in enumerate(jobs):
        t0, F = time.time(), keep[s]
        g = np.random.default_rng([2026, j])
        n = len(F)
        other = g.permutation(n)
        if name == "clean":
            np.savez(
                OUT / f"{s}.npz",
                label=np.array([[q in f["genres"] for q in genres] for f in F], np.float32),
                id=np.array([f["id"] for f in F]),
            )
        if (OUT / f"{s}_{name}_image.npy").exists():
            continue
        text_done = (OUT / f"{s}_{name}_text.npy").exists()
        if not text_done:
            plots = [f["plot"] for f in F]
            if kinds:
                plots = [
                    hurt_text(
                        p.split()[:200],
                        str(g.choice(kinds["text"])),
                        g.random() if level is None else level,
                        g,
                        vocab,
                        plots[o].split()[:200],
                    )
                    for p, o in zip(plots, other)
                ]
            with torch.autocast("cpu", torch.bfloat16):
                xt, mt = P.text_features(plots, W, 50, 64)
            if s == "train" and name == "clean":
                stats["text"] = fit_stats(xt, mt)
                np.savez(OUT / "stats_text.npz", *stats["text"])
            a, b = np.load(OUT / "stats_text.npz").values()
            np.save(
                OUT / f"{s}_{name}_text.npy",
                (np.clip((xt.astype(np.float32) - a) / b, -10, 10) * mt[..., None]).astype(np.float16),
            )
            np.save(OUT / f"{s}_{name}_mask.npy", mt)
        place = [f["poster"] for f in F]
        if kinds:
            pics = np.empty((n, GRID, GRID, 3), np.uint8)
            for i in range(n):
                pics[i] = hurt_image(
                    posters[place[i]],
                    str(g.choice(kinds["image"])),
                    g.random() if level is None else level,
                    g,
                    posters[place[other[i]]].astype(np.float32),
                )
            xi, mi = P.image_features(pics, range(n), W, 64)
        else:
            xi, mi = P.image_features(posters, place, W, 64)
        if s == "train" and name == "clean":
            np.savez(OUT / "stats_image.npz", *fit_stats(xi, mi))
        a, b = np.load(OUT / "stats_image.npz").values()
        np.save(OUT / f"{s}_{name}_image.npy", np.clip((xi.astype(np.float32) - a) / b, -10, 10).astype(np.float16))
        (OUT / f"{s}_{name}_done").touch()
        print("DONE", s, name, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "read":
        P.read_archive("film/mmimdb.tar.gz", C)
    else:
        main()

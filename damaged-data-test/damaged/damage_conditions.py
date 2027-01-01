"""The measuring conditions, made once and shared by every model."""

from damaged.common import *


def scene(split, kinds=None, seed=0, **k):
    x, y, p = raw(split)
    st, sg = stats()
    out, who = [], []
    g = torch.Generator().manual_seed(seed)
    for i in range(0, len(y), 1000):
        b = {m: x[m][i : i + 1000].clone() for m in MODES}
        if kinds:
            b, w = damage(b, sg, g, kinds, **k)
            who.append(w)
        out.append(ready(b, st))
    f = {m: torch.cat([o[m] for o in out]) for m in MODES}
    return f, ({m: torch.cat([w[m] for w in who]) for m in MODES} if kinds else None), y, p


LIST = {"clean": {}, "mixed_new": dict(kinds=UNSEEN), "mixed_trained": dict(kinds=SEEN)}
for m in MODES:
    LIST[f"severe_{m}"] = dict(kinds=UNSEEN, modes=(m,), two=0, partial=0, level=1.0)
for l in (0.0, 0.5, 1.0):
    LIST[f"level_{l:g}"] = dict(kinds=UNSEEN, level=l)
if __name__ == "__main__":
    torch.set_num_threads(4)
    for i, (n, k) in enumerate(LIST.items()):
        f, w, y, p = scene("night2", seed=100 + i, **k)
        torch.save({"f": {m: v.half() for m, v in f.items()}, "who": w}, f"cache/scene_{n}.pt")
        print(n, flush=True)

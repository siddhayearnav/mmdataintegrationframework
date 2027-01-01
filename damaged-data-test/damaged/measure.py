"""Score models on every condition. Usage: python -m damaged.measure out.json name=folder ..."""

import sys
import glob
import os

from multiprocessing import Pool
from damaged.common import *
from damaged.damage_conditions import LIST
from sklearn.metrics import f1_score
from sleepfusion.train import load_run


def load_any(path):
    if os.path.exists(path + "/spec.json"):
        from damaged.train import make

        s = json.load(open(path + "/spec.json"))
        m = make(s)
        m.load_state_dict(torch.load(path + "/best.pt")["model"])
        return m.eval()
    return load_run(LOGS, os.path.basename(path), {"eeg": 120, "eog": 60, "emg": 2}, "cpu")[0]


def one(a):
    name, path = a
    torch.set_num_threads(1)
    M = load_any(path)
    os.makedirs("preds", exist_ok=True)
    out = {}
    y = np.load("cache/night2_label.npy")
    att = getattr(M, "fusion", "") == "attention"
    for c in LIST:
        d = torch.load(f"cache/scene_{c}.pt", mmap=True)
        f = {m: v.float() for m, v in d["f"].items()}
        P, G = run(M, f, gate=True) if att else (run(M, f), None)
        out[c] = P.astype(np.float16)
        if att:
            out["gate_" + c] = G.astype(np.float16)
        if d["who"] and c[:3] in ("mix", "sev"):
            out[c + "+hidden_by_hand"] = run(M, f, gone=d["who"]).astype(np.float16)
        if hasattr(M, "trust") and c[:3] in ("cle", "mix", "sev"):
            with torch.no_grad():
                out["trust_" + c] = (
                    torch.stack(
                        [torch.sigmoid(M.trust[m](f[m], torch.ones(f[m].shape[:2], dtype=torch.bool))) for m in MODES],
                        1,
                    )
                    .numpy()
                    .astype(np.float16)
                )
    key = f"{name}__{os.path.basename(path)}"
    np.savez(f"preds/{key}.npz", **out)
    return (
        name,
        key,
        {c: f1_score(y, v.argmax(1), average="macro") for c, v in out.items() if v.shape[-1] == 5 and v.ndim == 2},
    )


if __name__ == "__main__":
    jobs = [(a.split("=")[0], p) for a in sys.argv[2:] for p in sorted(glob.glob(a.split("=")[1]))]
    res = {}
    with Pool(4) as pool:
        for n, k, r in pool.imap(one, jobs):
            res.setdefault(n, {})[k] = r
    old = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else {}
    old.update(res)
    json.dump(old, open(sys.argv[1], "w"), indent=1)
    names = list(old)
    print("macro-F1, mean of seeds".ljust(34), *[n.rjust(16) for n in names])
    for c in next(iter(next(iter(old.values())).values())):
        print(
            c.ljust(34),
            *[
                f"{np.mean([r[c] for r in old[n].values()]):.3f}±{np.std([r[c] for r in old[n].values()]):.3f}".rjust(
                    16
                )
                for n in names
            ],
        )

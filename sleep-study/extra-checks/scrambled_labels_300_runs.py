# Diagnosis only: 300 scrambles with a small exact model (ridge on time-averaged inputs), same data and split. Nothing to pick from.
import sys
import os
import numpy as np
import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [R]
from sleepfusion.data import load, MODES
from sleepfusion.metrics import score

torch.set_num_threads(4)
d = load(f"{R}/data/sleep_edf")
f = lambda s: torch.cat([s.x[m].mean(1) for m in MODES] + [torch.ones(len(s), 1)], 1)
A, B = f(d["train"]), f(d["valid"])
y, yv = d["train"].label, d["valid"].label.numpy()
K = 300
P = torch.linalg.solve(A.T @ A + 10 * torch.eye(A.shape[1]), A.T)
share = np.bincount(y, minlength=5) / len(y)
run = lambda lab: (B @ (P @ torch.nn.functional.one_hot(lab, 5).float())).numpy()
print("true labels kappa", round(score(run(y), yv)["kappa"], 3))
Y = torch.nn.functional.one_hot(d["valid"].label, 5).float()
Y -= Y.mean(0)
k = []
c = []
for s in range(K):
    q = run(y[torch.as_tensor(np.random.default_rng(5000 + s).permutation(len(y)))])
    k.append(score(q - share, yv)["kappa"])
    c.append(float((torch.tensor(q) * Y).sum()))  # minus share: compare stages on equal terms
k, c = np.array(k), np.array(c)
print(
    "scrambled kappa mean",
    k.mean().round(4),
    "se",
    (k.std(ddof=1) / K**0.5).round(4),
    "sd",
    k.std().round(3),
    "min",
    k.min().round(3),
    "max",
    k.max().round(3),
    "share>0",
    (k > 0).mean(),
)
print("alignment with truth: mean/se", c.mean() / (c.std(ddof=1) / K**0.5), "share>0", (c > 0).mean())

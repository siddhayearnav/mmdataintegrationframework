"""What the gate and the trust values do when a signal is damaged."""

import glob
import numpy as np

MODES = ("eeg", "eog", "emg")
for n in ("old_ours", "ours_hurt", "ours_soft"):
    F = [np.load(f) for f in sorted(glob.glob(f"preds/{n}__*"))]
    for i, m in enumerate(MODES):
        a = np.array([[f["gate_clean"][:, i].mean(), f[f"gate_severe_{m}"][:, i].mean()] for f in F])
        t = ""
        if n == "ours_soft":
            t = f"trust {np.mean([f['trust_clean'][:, i].mean() for f in F]):.2f} -> {np.mean([f['trust_severe_' + m][:, i].mean() for f in F]):.2f}"
        print(
            n.ljust(10),
            m,
            "gate weight, undamaged -> severely damaged: %.3f (sd %.3f) -> %.3f (sd %.3f)"
            % (a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 1].std()),
            t,
        )

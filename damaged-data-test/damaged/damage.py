"""Damage a raw signal in a known way, and turn raw signals into the features the models read."""

import torch

MODES = ("eeg", "eog", "emg")
RATE = {"eeg": 100, "eog": 100, "emg": 1}
STEPS, SEC = 15, 2
SEEN = ("noise", "loose", "drift")  # used in training
UNSEEN = ("pops", "clipped", "crosstalk")  # only ever used for measuring


def features(m, x):
    """windows x channels x samples -> windows x 15 steps x features. Same as sleepfusion.data."""
    if m == "emg":
        return x.reshape(len(x), STEPS, SEC)
    n = RATE[m] * SEC
    y = x.reshape(len(x), x.shape[1], STEPS, n)
    y = y - y.mean(-1, keepdim=True)
    p = torch.fft.rfft(y * torch.hann_window(n, periodic=False, dtype=x.dtype), dim=-1).abs() ** 2 / n
    return torch.log10(p[..., 1:61] + 1e-3).permute(0, 2, 1, 3).reshape(len(x), STEPS, -1)


def u(n, lo, hi, g):
    return lo * (hi / lo) ** torch.rand(n, 1, 1, generator=g)  # log-uniform


def hurt(x, m, kind, sigma, g, level=None):
    """The fully damaged version of x. level None = random strength, else 0 (mild) to 1 (severe)."""
    n, c, t = x.shape
    r = RATE[m]
    s = torch.rand(n, 1, 1, generator=g) if level is None else torch.full((n, 1, 1), float(level))
    mix = lambda lo, hi: lo * (hi / lo) ** s
    if kind == "noise":
        y = x + mix(0.3, 8) * sigma * torch.randn(n, c, t, generator=g)
    elif kind == "loose":
        y = x * mix(0.5, 0.005) + mix(0.01, 0.3) * sigma * torch.randn(n, c, t, generator=g)
    elif kind == "drift":
        w = torch.randn(n, c, t // (r // 5 if r > 1 else 3) + 2, generator=g).cumsum(
            -1
        )  # a slow random walk, as when the sleeper moves
        w = torch.nn.functional.interpolate(w, size=t, mode="linear")
        w = w - w.mean(-1, keepdim=True)
        y = x + mix(1, 20) * sigma * w / w.std(-1, keepdim=True).clamp(min=1e-3)
    elif kind == "pops":
        hit = (
            (torch.rand(n, c, t, generator=g) < mix(0.1, 2) / r).float()
            * torch.randn(n, c, t, generator=g).sign()
            * mix(5, 30)
            * sigma
        )
        if r > 1:
            k = torch.exp(-torch.arange(50.0) / 10).flip(0).view(1, 1, -1)
            hit = torch.nn.functional.conv1d(torch.nn.functional.pad(hit.view(n * c, 1, t), (49, 0)), k).view(n, c, t)
        y = x + hit
    elif kind == "clipped":
        lim = mix(1, 0.03) * sigma
        y = torch.minimum(torch.maximum(x * 1, -lim), lim)
    elif kind == "crosstalk":
        a = mix(0.3, 1)
        y = (1 - a) * x + a * x[torch.randperm(n, generator=g)]  # another moment's signal leaks in
    return y.clamp(-1.4, 5.4) if m == "emg" else y  # the range of the muscle recorder


def stretch(n, t, r, g, partial):
    """1 where the damage sits. partial: chance that it covers only part (20 to 80%) of the window."""
    pos = torch.arange(t).view(1, 1, t) / t
    ln = 0.2 + 0.6 * torch.rand(n, 1, 1, generator=g)
    a = torch.rand(n, 1, 1, generator=g) * (1 - ln)
    whole = torch.rand(n, 1, 1, generator=g) >= partial
    return ((pos >= a) & (pos < a + ln)) | whole


def damage(x, sigma, g, kinds, p=1.0, two=0.3, modes=MODES, level=None, partial=0.5):
    """x: raw signals by mode. Each window is hit with chance p, in one signal, or in two with chance `two`. Returns signals and who was hit."""
    n = len(x[modes[0]])
    chosen = torch.rand(n, generator=g) < p
    k = 1 + (torch.rand(n, generator=g) < (two if len(modes) > 1 else 0)).long()
    rank = torch.rand(n, len(modes), generator=g).argsort(1).argsort(1)
    out, who = dict(x), {}
    for i, m in enumerate(modes):
        hit = chosen & (rank[:, i] < k)
        who[m] = hit
        which = torch.randint(0, len(kinds), (n,), generator=g)
        y = x[m].clone()
        for j, kind in enumerate(kinds):
            rows = (hit & (which == j)).nonzero().squeeze(1)
            if len(rows) == 0:
                continue
            v = x[m][rows]
            put = stretch(len(rows), v.shape[-1], RATE[m], g, partial)
            y[rows] = torch.where(put, hurt(v, m, kind, sigma[m], g, level), v)
        out[m] = y
    for m in MODES:
        who.setdefault(m, torch.zeros(n, dtype=torch.bool))
    return out, who

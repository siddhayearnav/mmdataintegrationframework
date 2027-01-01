"""The current model with one addition: a soft mask. The current model knows only "there" (1) or "missing" (0).
Here every 2-second step of every signal gets a trust value between 0 and 1, and that value is used in every place
where the current model uses its mask: attention, averaging, and the gate. Trust 1 everywhere gives the current model back;
trust 0 for a whole signal gives the current model with that signal missing."""

import torch
from torch import nn

from sleepfusion.models import SentimentModel, count_parameters


class Trust(nn.Module):
    """Looks at one signal before any mixing: each step, next to the window's own average and spread."""

    def __init__(self, d, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * d, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[2].bias, 2.0)

    def forward(self, x, mask):
        w = mask.unsqueeze(-1).to(x.dtype)
        n = w.sum(1, keepdim=True).clamp(min=1)
        x = x * w
        mean = (x * w).sum(1, keepdim=True) / n
        sd = (((x - mean) ** 2 * w).sum(1, keepdim=True) / n + 1e-6).sqrt()
        return self.net(torch.cat([x, mean.expand_as(x), sd.expand_as(x)], -1)).squeeze(-1)


def attend(block, query, key, key_mask, trust):
    """Same attention layer; distrusted steps get less attention, and a distrusted signal speaks more quietly."""
    present = key_mask.any(1)
    n, h = len(key), block.attn.num_heads
    bias = trust.clamp(min=1e-4).log().masked_fill(~key_mask & present.unsqueeze(1), float("-inf"))
    bias = bias.view(n, 1, 1, -1).expand(n, h, query.shape[1], -1).reshape(n * h, query.shape[1], -1)
    return block.attn(query, key, key, attn_mask=bias, need_weights=False)[0] * present.view(-1, 1, 1)


class SoftMaskModel(SentimentModel):
    def __init__(self, in_dims, modes, *a, use_in=("attention", "average", "gate"), **k):
        super().__init__(in_dims, modes, *a, **k)
        self.use_in = use_in
        self.trust = nn.ModuleDict({m: Trust(in_dims[m]) for m in modes})
        self.logits = None

    def encode(self, m, x, mask, q):
        e = self.encoders[m]
        k = mask.unsqueeze(-1)
        x = x.masked_fill(~k, 0.0)
        z = (e.drop(e.project(x)) + e.position[:, : x.shape[1]]) * k
        h = e.norm1(z)
        z = z + e.drop(attend(e.attn, h, h, mask, q))
        z = z + e.drop(e.ff(e.norm2(z)))
        return z * k

    def forward(self, x, mask, return_gate=False, force=None):
        self.logits = {m: self.trust[m](x[m], mask[m]) for m in self.modes}
        q = {m: torch.sigmoid(self.logits[m]) for m in self.modes} if force is None else force
        one = {m: torch.ones_like(q[m]) for m in self.modes}
        qa, qp, qg = (q if part in self.use_in else one for part in ("attention", "average", "gate"))
        overall = lambda t: torch.stack([(t[m] * mask[m]).sum(1) / mask[m].sum(1).clamp(min=1) for m in self.modes], 1)
        present = torch.stack([mask[m].any(1) for m in self.modes], 1)
        flags = present.to(torch.float32)
        z = {m: self.encode(m, x[m], mask[m], qa[m]) for m in self.modes}
        if self.use_attention:
            nz = {m: self.cross_norm[m](z[m]) for m in self.modes}
            loud = overall(qa)
            at = {m: i for i, m in enumerate(self.modes)}
            z = {
                a: z[a]
                + sum(
                    attend(self.cross[f"{a}_from_{b}"], nz[a], nz[b], mask[b], qa[b]) * loud[:, at[b]].view(-1, 1, 1)
                    for b in self.modes
                    if b != a
                )
                for a in self.modes
            }
        pooled = []
        for m in self.modes:
            w = (qp[m] * mask[m]).unsqueeze(-1)
            pooled.append(self.pool_norm[m]((z[m] * w).sum(1) / w.sum(1).clamp(min=1e-4)))
        pooled = torch.stack(pooled, 1) * flags.unsqueeze(-1)
        g = overall(qg)
        if self.fusion == "concat":
            soft = flags * g
            return self.head(torch.cat([(pooled * soft.unsqueeze(-1)).flatten(1), soft], 1))
        s = torch.zeros_like(flags)
        if self.use_gate:
            s = torch.cat([self.gate[m](pooled[:, i]) for i, m in enumerate(self.modes)], 1)
        s = (s + g.clamp(min=1e-4).log()).masked_fill(~present, -1e4)
        gate = torch.softmax(s, 1) * flags
        out = torch.where(present.any(1, keepdim=True), self.head((gate.unsqueeze(-1) * pooled).sum(1)), self.prior)
        return (out, gate) if return_gate else out

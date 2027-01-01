"""Copied from ../msa-fusion/msa/models.py. The only change: `outputs` sets how many numbers the last layer gives
(1 score for sentiment, 5 sleep stages here). tests/test_models.py checks that nothing else moved.

The models: one mode alone, simple concat fusion, and our attention fusion with a gate.

All of them share the same encoder, so a difference in score comes from the fusion.
"""
import torch
from torch import nn


def masked_mean(z, mask):
    """Average over real time steps. Gives zeros for a clip whose mode is missing."""
    weight = mask.unsqueeze(-1).to(z.dtype)
    return (z * weight).sum(1) / weight.sum(1).clamp(min=1)


class Attention(nn.Module):
    """Attention that stays safe when a clip has nothing to look at (its mode is missing)."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)

    def forward(self, query, key, key_mask):
        present = key_mask.any(1)
        # Softmax over zero items gives NaN, so open the mask for absent clips and erase the output below.
        hidden = ~key_mask & present.unsqueeze(1)
        out, _ = self.attn(query, key, key, key_padding_mask=hidden, need_weights=False)
        return out * present.view(-1, 1, 1)


class Encoder(nn.Module):
    """Reads one mode over time and turns each step into `width` numbers."""

    def __init__(self, in_dim, width, heads, dropout, steps=50):
        super().__init__()
        self.project = nn.Linear(in_dim, width)
        self.position = nn.Parameter(torch.randn(1, steps, width) * 0.02)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads, dropout)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        m = mask.unsqueeze(-1)
        x = x.masked_fill(~m, 0.0)  # whatever sits in masked steps is erased before it can matter
        z = (self.drop(self.project(x)) + self.position[:, : x.shape[1]]) * m
        h = self.norm1(z)
        z = z + self.drop(self.attn(h, h, mask))
        z = z + self.drop(self.ff(self.norm2(z)))
        return z * m


class SentimentModel(nn.Module):
    """fusion='concat' joins the mode summaries. fusion='attention' is our model.

    With one mode, both reduce to the same thing: encoder, average, output layer.
    use_attention and use_gate switch off one part of our model for the ablations.
    """

    def __init__(self, in_dims, modes, fusion, width, heads=4, dropout=0.1, prior=0.0,
                 use_attention=True, use_gate=True, outputs=1):
        super().__init__()
        self.modes, self.fusion = tuple(modes), fusion
        self.use_attention = use_attention and fusion == "attention" and len(modes) > 1
        self.use_gate = use_gate and fusion == "attention" and len(modes) > 1
        self.register_buffer("prior", torch.as_tensor(prior, dtype=torch.float32))  # the answer when no mode is available
        self.encoders = nn.ModuleDict({m: Encoder(in_dims[m], width, heads, dropout) for m in modes})
        if self.use_attention:
            self.cross = nn.ModuleDict({f"{a}_from_{b}": Attention(width, heads, dropout)
                                        for a in modes for b in modes if a != b})
            self.cross_norm = nn.ModuleDict({m: nn.LayerNorm(width) for m in modes})
        self.pool_norm = nn.ModuleDict({m: nn.LayerNorm(width) for m in modes})
        if self.use_gate:
            self.gate = nn.ModuleDict({m: nn.Linear(width, 1) for m in modes})
        concat = fusion == "concat" and len(modes) > 1
        head_in = len(modes) * (width + 1) if concat else width
        self.head = nn.Sequential(nn.Linear(head_in, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, outputs))

    def forward(self, x, mask, return_gate=False):
        z = {m: self.encoders[m](x[m], mask[m]) for m in self.modes}
        present = torch.stack([mask[m].any(1) for m in self.modes], 1)  # clips x modes
        if self.use_attention:
            normed = {m: self.cross_norm[m](z[m]) for m in self.modes}
            z = {a: z[a] + sum(self.cross[f"{a}_from_{b}"](normed[a], normed[b], mask[b])
                               for b in self.modes if b != a) for a in self.modes}
        pooled = torch.stack([self.pool_norm[m](masked_mean(z[m], mask[m])) for m in self.modes], 1)
        flags = present.to(pooled.dtype)
        pooled = pooled * flags.unsqueeze(-1)
        gate = flags / flags.sum(1, keepdim=True).clamp(min=1)  # equal weights, used when there is no gate
        if len(self.modes) > 1 and self.fusion == "concat":
            summary = torch.cat([pooled.flatten(1), flags], 1)  # the flags tell it which modes are there
        else:
            if self.use_gate:
                score = torch.cat([self.gate[m](pooled[:, i]) for i, m in enumerate(self.modes)], 1)
                score = score.masked_fill(~present, -1e4)
                gate = torch.softmax(score, 1) * flags
            summary = (gate.unsqueeze(-1) * pooled).sum(1)
        out = self.head(summary).squeeze(-1)
        has_any = present.any(1).view(-1, *[1] * (out.dim() - 1))
        out = torch.where(has_any, out, self.prior.to(out.dtype))
        return (out, gate) if return_gate else out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build(spec, in_dims, cfg, prior=0.0, outputs=1):
    """Pick the width that lands closest to the shared parameter budget, then build the model."""
    heads = cfg["model"]["heads"]

    def make(width):
        return SentimentModel(in_dims, spec["modes"], spec["fusion"], width, heads, spec["dropout"], prior,
                              spec.get("use_attention", True), spec.get("use_gate", True), outputs)

    def size(width):
        with torch.device("meta"):  # shapes only, no memory and no random numbers used
            return count_parameters(make(width))

    width = min(range(heads, 513, heads), key=lambda w: abs(size(w) - cfg["model"]["target_params"]))
    return make(width), width

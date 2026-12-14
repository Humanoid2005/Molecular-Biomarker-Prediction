import math
import torch
import torch.nn as nn


class Standardise(nn.Module):
    """x -> (x - input_mean) / input_std with fixed per-dimension statistics of the training patches
    (set_standardisation; buffers, so saved in the checkpoint). Defaults (0, 1) leave x unchanged. The GNN's
    input step."""

    def __init__(self, in_dim=384):
        super().__init__()
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))

    def set_standardisation(self, mean, std, min_std=1e-4):
        self.input_mean.copy_(torch.as_tensor(mean, dtype=self.input_mean.dtype))
        self.input_std.copy_(torch.as_tensor(std, dtype=self.input_std.dtype).clamp_min(min_std))

    def forward(self, x):
        return (x - self.input_mean) / self.input_std


def attention_diagnostics(h, a):
    """Per slide, for the per-epoch log: attention entropy / log(N) (1 = uniform), the largest patch weight,
    and the effective rank of the centred features h (exp entropy of normalised singular values)."""
    s = torch.linalg.svdvals(h - h.mean(0))
    p = s / s.sum().clamp_min(1e-12)
    return dict(attention_entropy=float(torch.special.entr(a).sum() / math.log(max(len(a), 2))),
                attention_max=float(a.max()), feature_rank=float(torch.exp(torch.special.entr(p).sum())))

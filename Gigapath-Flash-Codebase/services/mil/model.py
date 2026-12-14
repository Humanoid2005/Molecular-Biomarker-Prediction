import math
import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Patch embeddings [N, in_dim] -> features [N, dim]: DTFD-MIL's DimReduction (bias-free Linear +
    activation) as a self-normalising layer: Linear -> nn.SELU -> nn.AlphaDropout (training only).

    SELU keeps activations at mean 0 and variance 1 when its input has them, and AlphaDropout drops units
    to SELU's negative saturation value and rescales, so dropout does not shift that mean and variance as
    nn.Dropout would. The input is standardised per dimension and the Linear is kept semi-orthogonal
    (parametrizations.orthogonal: its dim rows stay orthonormal), so each pre-activation is a unit-norm
    projection of a standardised input, the unit-variance input SELU's self-normalisation assumes; the
    Linear can rotate and select input directions but not stretch them. orthogonal_map="matrix_exp": the
    default for a non-square matrix, "householder", stores signs on the diagonal and reads them with .int(),
    so Adam's weight decay (1.0 -> 0.9999 -> 0) zeroes the whole matrix after one step.

    The input is first standardised per dimension, (x - input_mean) / input_std, with fixed statistics
    of the training patches (set_standardisation; not learned). They are buffers, so they are saved in
    every checkpoint and the same scaling is applied at evaluation. Defaults (0, 1) leave x unchanged.
    """

    def __init__(self, in_dim=384, dim=128, dropout=0.5):
        super().__init__()
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))
        projection = nn.utils.parametrizations.orthogonal(nn.Linear(in_dim, dim, bias=False),
                                                             orthogonal_map="matrix_exp")
        self.layers = nn.Sequential(projection, nn.SELU(), nn.AlphaDropout(dropout))

    def set_standardisation(self, mean, std, min_std=1e-4):
        self.input_mean.copy_(torch.as_tensor(mean, dtype=self.input_mean.dtype))
        self.input_std.copy_(torch.as_tensor(std, dtype=self.input_std.dtype).clamp_min(min_std))

    def forward(self, x):
        return self.layers((x - self.input_mean) / self.input_std)


class Standardise(nn.Module):
    """x -> (x - input_mean) / input_std with fixed per-dimension statistics of the training patches
    (set_standardisation; buffers, so saved in the checkpoint). Defaults (0, 1) leave x unchanged. The input
    step of ABMIL and CLAM (the Encoder does the same for DTFD)."""

    def __init__(self, in_dim=384):
        super().__init__()
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))

    def set_standardisation(self, mean, std, min_std=1e-4):
        self.input_mean.copy_(torch.as_tensor(mean, dtype=self.input_mean.dtype))
        self.input_std.copy_(torch.as_tensor(std, dtype=self.input_std.dtype).clamp_min(min_std))

    def forward(self, x):
        return (x - self.input_mean) / self.input_std


class AdditiveAttention(nn.Module):
    """Additive (tanh) attention scores, features [N, dim] -> [N]: w^T tanh(V h_n). Ilse et al.'s ABMIL
    "attention" (not the gated variant) and CLAM's Attn_Net (gate=False): Linear(dim, attention_dim) ->
    Tanh -> Dropout -> Linear(attention_dim, 1). Unnormalised; softmax over the patches gives the weights."""

    def __init__(self, dim, attention_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, attention_dim), nn.Tanh(), nn.Dropout(dropout),
                                 nn.Linear(attention_dim, 1))

    def forward(self, h):
        return self.net(h).squeeze(-1)


def attention_diagnostics(h, a):
    """Per slide, for the per-epoch log: attention entropy / log(N) (1 = uniform), the largest patch weight,
    and the effective rank of the centred features h (exp entropy of normalised singular values)."""
    s = torch.linalg.svdvals(h - h.mean(0))
    p = s / s.sum().clamp_min(1e-12)
    return dict(attention_entropy=float(torch.special.entr(a).sum() / math.log(max(len(a), 2))),
                attention_max=float(a.max()), feature_rank=float(torch.exp(torch.special.entr(p).sum())))


class AttentionPool(nn.Module):
    """Attention pooling with one learned query: features [N, dim] -> (pooled [dim], weights [N], null
    weight). nn.MultiheadAttention (one head, q,k,v scaled dot-product) with need_weights=True returns the
    weights used for the patch scores. add_zero_attn=True adds an all-zero key and value, a "nothing" slot:
    a bag without relevant patches can put its weight there instead of spreading it over background, so
    the patch weights sum to 1 - null weight. dropout: nn.MultiheadAttention's own dropout on the attention
    weights (training only; the returned weights are before it), so a step cannot rest on a few patches."""

    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attention = nn.MultiheadAttention(dim, num_heads=1, batch_first=True, add_zero_attn=True,
                                               dropout=dropout)

    def forward(self, h):
        pooled, weights = self.attention(self.query, h[None], h[None], need_weights=True)
        weights = weights.view(-1)
        return pooled.view(-1), weights[:-1], weights[-1]

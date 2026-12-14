import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """GigaTIME-flash patch maps [N, 16, 16, 42] -> features [N, 64].

    [16, 16, 42] -> Conv (stride 2) + ReLU -> [8, 8, 42] -> flatten -> 42 channel tokens of dim 64
    -> scaled dot-product attention over the 42 tokens with one learned query -> [64]:
    softmax(q K^T / sqrt(64)) V, with K = tokens W_k, V = ReLU(tokens W_v).

    Input standardised per channel with fixed training statistics (buffers, saved in the checkpoint).
    Patches are encoded `chunk` at a time, each chunk moved to the model's device here: a slide can stay on
    the CPU (~4.3 GB in float16 at 200k patches) and the GPU holds one chunk (~0.4 GB in float32).
    """

    chunk = 8192
    token_dim = 64  # 8 x 8 cells after the conv

    def __init__(self, in_dim=42):
        super().__init__()
        self.register_buffer("input_mean", torch.zeros(in_dim))
        self.register_buffer("input_std", torch.ones(in_dim))

        # 16 x 16 -> 8 x 8, one map per channel.
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        self.scale = self.token_dim ** -0.5
        self.query = nn.Parameter(torch.randn(self.token_dim) * self.scale)
        self.key = nn.Linear(self.token_dim, self.token_dim)
        self.value = nn.Sequential(
            nn.Linear(self.token_dim, self.token_dim)
        )

    def set_standardisation(self, mean, std, min_std=1e-4):
        self.input_mean.copy_(torch.as_tensor(mean, dtype=self.input_mean.dtype))
        self.input_std.copy_(torch.as_tensor(std, dtype=self.input_std.dtype).clamp_min(min_std))

    def forward(self, x):
        device = self.input_mean.device
        parts = [self._encode(part.to(device, non_blocking=True)) for part in x.split(self.chunk)]
        return torch.cat(parts)

    def _encode(self, x):
        x = (x.float() - self.input_mean) / self.input_std  # [n, 16, 16, 42]
        x = x.permute(0, 3, 1, 2)                            # [n, 42, 16, 16]

        tokens = self.conv(x).flatten(2)                     # [n, 42, 64]

        scores = self.key(tokens) @ self.query * self.scale  # [n, 42]
        weights = F.softmax(scores, dim=-1)

        pooled = weights.unsqueeze(1) @ self.value(tokens)   # [n, 1, 64]
        return pooled.squeeze(1)                             # [n, 64]


class Attention(nn.Module):
    """Scaled dot-product attention pooling with one learned query: features [N, dim] ->
    (pooled [dim], weights [N]). weights = softmax(q K^T / sqrt(attn_dim)), K = h W_k, V = h W_v.
    dropout: on the attention weights (training only; the returned weights are before it), so a step cannot
    rest on a few patches."""

    def __init__(self, dim, attn_dim=128, dropout=0.0):
        super().__init__()
        self.scale = attn_dim ** -0.5
        self.query = nn.Parameter(torch.randn(attn_dim))
        self.key = nn.Linear(dim, attn_dim)
        self.value = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        scores = self.key(h) @ self.query * self.scale  # [N]
        weights = F.softmax(scores, dim=0)

        pooled = self.dropout(weights) @ self.value(h)   # [dim]
        return pooled, weights


class Classifier(nn.Module):
    """Feature [..., dim] -> logit [..., 1]: a two-layer MLP. Returns raw logits (the loss and the
    pipeline apply the sigmoid)."""

    def __init__(self, dim):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, f):
        return self.classifier(f)

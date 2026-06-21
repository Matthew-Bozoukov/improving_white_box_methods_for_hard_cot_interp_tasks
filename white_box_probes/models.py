from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LinearProbe(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


class MLPProbe(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MultiMaxProbe(nn.Module):
    """Multi-head hard-max sequence probe from Kramar et al. 2026."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, num_heads: int = 10, dropout: float = 0.0) -> None:
        super().__init__()
        self.token_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.values = nn.Linear(hidden_dim, num_heads, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.token_mlp(x)
        token_scores = self.values(y)
        if mask is not None:
            token_scores = token_scores.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        return token_scores.max(dim=1).values.sum(dim=-1) + self.out_bias


class MaxRollingMeansAttentionProbe(nn.Module):
    """Attention-weighted max of rolling means over fixed-width token windows."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 10,
        window_size: int = 10,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.token_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.queries = nn.Linear(hidden_dim, num_heads, bias=False)
        self.values = nn.Linear(hidden_dim, num_heads, bias=False)
        self.out_bias = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.token_mlp(x)
        attn_logits = self.queries(y)
        values = self.values(y)
        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), -torch.inf)

        # Global softmax weights match the paper's alpha_j, then windows renormalize locally.
        attn = torch.softmax(attn_logits, dim=1)
        weighted_values = attn * values
        numerator = _rolling_sum(weighted_values, self.window_size)
        denominator = _rolling_sum(attn, self.window_size).clamp_min(1e-8)
        window_scores = numerator / denominator

        if mask is not None:
            window_mask = _rolling_sum(mask.float().unsqueeze(-1), self.window_size).squeeze(-1) > 0
            window_scores = window_scores.masked_fill(~window_mask.unsqueeze(-1), -torch.inf)
        return window_scores.max(dim=1).values.sum(dim=-1) + self.out_bias


def _rolling_sum(x: torch.Tensor, window_size: int) -> torch.Tensor:
    # x: [batch, seq, heads]. Avg-pool gives trailing-window sums after left padding.
    transposed = x.transpose(1, 2)
    padded = F.pad(transposed, (window_size - 1, 0))
    return F.avg_pool1d(padded, kernel_size=window_size, stride=1).transpose(1, 2) * window_size


def is_sequence_probe(kind: str) -> bool:
    return kind in {"multimax", "max_rolling_means_attention"}


def build_probe(
    kind: str,
    input_dim: int,
    hidden_dim: int = 256,
    dropout: float = 0.0,
    num_heads: int = 10,
    window_size: int = 10,
) -> nn.Module:
    if kind == "linear_mean_last_5":
        return LinearProbe(input_dim)
    if kind == "mlp_last_token":
        return MLPProbe(input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if kind == "multimax":
        return MultiMaxProbe(input_dim, hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)
    if kind == "max_rolling_means_attention":
        return MaxRollingMeansAttentionProbe(
            input_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            window_size=window_size,
            dropout=dropout,
        )
    raise ValueError(f"Unknown probe kind: {kind}")

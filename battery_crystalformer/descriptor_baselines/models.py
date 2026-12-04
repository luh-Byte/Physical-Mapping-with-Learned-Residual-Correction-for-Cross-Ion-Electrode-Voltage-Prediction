from __future__ import annotations

import torch
from torch import nn


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class CaiMHAResNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        ff_dim: int = 2048,
        res_blocks: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, embed_dim, kernel_size=7, padding=3),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )
        self.resnet = nn.Sequential(*[ResidualBlock1D(embed_dim, dropout) for _ in range(res_blocks)])
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
        )
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x[:, None, :])
        z = self.resnet(z).transpose(1, 2)
        attn_out = self.attn(z, z, z, need_weights=False)[0]
        z = z + attn_out
        z = z + self.ff(z)
        pooled = z.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def build_model(name: str, input_dim: int, **kwargs) -> nn.Module:
    if name == "cai_mha_resnet":
        return CaiMHAResNet(
            input_dim=input_dim,
            embed_dim=int(kwargs.get("embed_dim", 512)),
            num_heads=int(kwargs.get("num_heads", 8)),
            ff_dim=int(kwargs.get("ff_dim", 2048)),
            res_blocks=int(kwargs.get("res_blocks", 3)),
            dropout=float(kwargs.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown descriptor baseline model: {name}")

from __future__ import annotations

import torch
from torch import nn


SUPPORTED_HEAD_TYPES = {
    "relation_transformer_v2",
    "relation_transformer_v2_ion_dual_plus",
}


class GatedResidualAdapter(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, dim),
        )
        self.gate = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gate(x) * self.ff(x)


class SwiGLU(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.w = nn.Linear(in_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.w(x).chunk(2, dim=-1)
        return self.out(self.dropout(value * torch.nn.functional.silu(gate)))


class IonConditioner(nn.Module):
    def __init__(self, feature_dim: int, embedding_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class PairRelationRegressor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        heads: int = 8,
        relation_layers: int = 2,
        dropout: float = 0.18,
        head_type: str = "relation_transformer_v2_ion_dual_plus",
        ion_feature_dim: int = 0,
        ion_condition: bool = False,
    ) -> None:
        super().__init__()
        if head_type not in SUPPORTED_HEAD_TYPES:
            raise ValueError(f"Unknown head_type: {head_type}. Supported: {sorted(SUPPORTED_HEAD_TYPES)}")

        self.head_type = head_type
        self.use_ion = ion_condition or head_type == "relation_transformer_v2_ion_dual_plus"
        self.use_dual_branch = head_type == "relation_transformer_v2_ion_dual_plus"
        self.learned_relation_token_count = 4 if self.use_dual_branch else 2

        self.charge_input_norm = nn.LayerNorm(embedding_dim)
        self.discharge_input_norm = nn.LayerNorm(embedding_dim)
        self.charge_adapter = GatedResidualAdapter(embedding_dim, hidden_dim, dropout)
        self.discharge_adapter = GatedResidualAdapter(embedding_dim, hidden_dim, dropout)
        if self.use_ion:
            if ion_feature_dim <= 0:
                raise ValueError("ion_feature_dim must be positive for ion-conditioned heads")
            self.ion_conditioner = IonConditioner(ion_feature_dim, embedding_dim, hidden_dim, dropout)

        self.cross = nn.MultiheadAttention(embedding_dim, heads, dropout=dropout, batch_first=True)
        self.cls = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.relation = nn.TransformerEncoder(encoder_layer, num_layers=relation_layers)
        self.token_norm = nn.LayerNorm(embedding_dim)
        self.token_ff = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.learned_relation = nn.Sequential(
            nn.LayerNorm(embedding_dim * 4),
            nn.Linear(embedding_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, embedding_dim * self.learned_relation_token_count),
        )
        self.pool_score = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 1),
        )

        concat_dim = embedding_dim * 3
        if self.use_dual_branch:
            concat_dim = embedding_dim * 4
            self.pair_branch = nn.Sequential(
                nn.LayerNorm(embedding_dim * 8),
                nn.Linear(embedding_dim * 8, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, embedding_dim),
                nn.LayerNorm(embedding_dim),
            )
            self.pair_gate = nn.Sequential(
                nn.LayerNorm(embedding_dim * 4),
                nn.Linear(embedding_dim * 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embedding_dim),
                nn.Sigmoid(),
            )
        self.regressor = nn.Sequential(
            nn.LayerNorm(concat_dim),
            SwiGLU(concat_dim, hidden_dim, dropout=dropout),
        )

    def forward(
        self,
        charged: torch.Tensor,
        discharged: torch.Tensor,
        ion_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_c = self.charge_adapter(self.charge_input_norm(charged))
        h_d = self.discharge_adapter(self.discharge_input_norm(discharged))

        dis_to_ch = self.cross(h_d[:, None], h_c[:, None], h_c[:, None], need_weights=False)[0].squeeze(1)
        ch_to_dis = self.cross(h_c[:, None], h_d[:, None], h_d[:, None], need_weights=False)[0].squeeze(1)

        base_tokens = torch.stack([h_d, h_c, h_d - h_c, torch.abs(h_d - h_c), h_d * h_c, dis_to_ch, ch_to_dis], dim=1)
        base_tokens = base_tokens + self.token_ff(self.token_norm(base_tokens))
        learned = self.learned_relation(torch.cat([h_d, h_c, h_d - h_c, h_d * h_c], dim=-1))
        learned = learned.view(h_c.shape[0], self.learned_relation_token_count, h_c.shape[-1])
        cls = self.cls.expand(h_c.shape[0], -1, -1)

        token_parts = [cls, base_tokens, learned]
        ion_token = None
        if self.use_ion:
            if ion_features is None:
                raise ValueError("ion_features is required for ion-conditioned heads")
            ion_token = self.ion_conditioner(ion_features)
            token_parts.append(ion_token[:, None])

        tokens = torch.cat(token_parts, dim=1)
        related_tokens = self.relation(tokens)
        weights = torch.softmax(self.pool_score(related_tokens).squeeze(-1), dim=-1)
        pooled = torch.sum(related_tokens * weights[..., None], dim=1)
        out_parts = [related_tokens[:, 0], pooled, related_tokens[:, 1:].mean(dim=1)]

        if self.use_dual_branch:
            if ion_token is None:
                raise ValueError("ion_features is required for relation_transformer_v2_ion_dual_plus")
            pair_features = torch.cat([h_d, h_c, h_d - h_c, torch.abs(h_d - h_c), h_d * h_c, dis_to_ch, ch_to_dis, ion_token], dim=-1)
            pair_out = self.pair_branch(pair_features)
            gate = self.pair_gate(torch.cat([out_parts[0], out_parts[1], out_parts[2], pair_out], dim=-1))
            out_parts.append(gate * pair_out)

        return self.regressor(torch.cat(out_parts, dim=-1)).squeeze(-1)

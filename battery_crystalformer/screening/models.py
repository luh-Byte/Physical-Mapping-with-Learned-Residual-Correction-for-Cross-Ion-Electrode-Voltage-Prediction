from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from battery_crystalformer.ion_features import ION_FEATURE_DIM
from battery_crystalformer.pair_model import PairRelationRegressor
from battery_crystalformer.screening.io import scaler_from_dict


ION_CONDITIONED_HEADS = {"relation_transformer_v2_ion_dual_plus"}


def _checkpoint_args(payload: dict[str, Any]) -> dict[str, Any]:
    args = payload.get("args") or {}
    return dict(args)


def load_pair_model(checkpoint: Path, emb_dim: int, device: str, scaler_key: str | None = None) -> tuple[PairRelationRegressor, Any]:
    payload = torch.load(checkpoint, map_location="cpu")
    args = _checkpoint_args(payload)
    head_type = args.get("head_type", "relation_transformer_v2_ion_dual_plus")
    use_ion = bool(args.get("ion_condition", False) or head_type in ION_CONDITIONED_HEADS)
    model = PairRelationRegressor(
        embedding_dim=emb_dim,
        hidden_dim=int(args.get("hidden_dim", 256)),
        heads=int(args.get("heads", 8)),
        relation_layers=int(args.get("relation_layers", 2)),
        dropout=float(args.get("dropout", 0.18)),
        head_type=head_type,
        ion_feature_dim=ION_FEATURE_DIM if use_ion else 0,
        ion_condition=bool(args.get("ion_condition", False)),
    )
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    if scaler_key is not None:
        scaler_payload = payload.get(scaler_key)
        if scaler_payload is None:
            raise ValueError(f"Checkpoint does not contain {scaler_key}: {checkpoint}")
    else:
        scaler_payload = payload.get("target_scaler") or payload.get("residual_scaler")
    if scaler_payload is None:
        raise ValueError(f"Checkpoint does not contain target_scaler or residual_scaler: {checkpoint}")
    return model, scaler_from_dict(scaler_payload)

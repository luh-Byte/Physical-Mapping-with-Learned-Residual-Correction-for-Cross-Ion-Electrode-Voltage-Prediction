from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from battery_crystalformer.targets import TargetScaler


@dataclass(frozen=True)
class SplitFold:
    fold: int
    train_indices: list[int]
    val_indices: list[int]
    heldout_ion: str | None = None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_embedding_map(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {str(key): emb for key, emb in zip(data["endpoint_ids"], data["embeddings"])}


def load_energy_cache(path: Path) -> dict[str, float]:
    data = np.load(path, allow_pickle=False)
    ids = [str(value) for value in data["endpoint_ids"]]
    key = "energy" if "energy" in data else "energy_per_atom"
    return dict(zip(ids, data[key].astype(float).tolist(), strict=True))


def load_folds(path: Path) -> list[SplitFold]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    folds = payload["folds"] if isinstance(payload, dict) else payload
    return [
        SplitFold(
            fold=int(fold.get("fold", fold.get("fold_id"))),
            train_indices=[int(idx) for idx in fold["train_indices"]],
            val_indices=[int(idx) for idx in fold["val_indices"]],
            heldout_ion=fold.get("heldout_ion"),
        )
        for fold in folds
    ]


def scaler_from_dict(payload: dict[str, Any]) -> TargetScaler:
    return TargetScaler(
        target=str(payload["target"]),
        transform=str(payload["transform"]),
        median=float(payload["median"]),
        iqr=float(payload["iqr"]),
    )


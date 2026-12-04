from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from pymatgen.core import Element


ION_FEATURE_DIM = 8


def _scaled_or_zero(value: Any, scale: float) -> float:
    try:
        if value is None:
            return 0.0
        out = float(value) / scale
        return out if np.isfinite(out) else 0.0
    except (TypeError, ValueError):
        return 0.0


@lru_cache(maxsize=None)
def working_ion_features(symbol: str | None) -> np.ndarray:
    """Return a compact, deterministic descriptor for a working ion element."""
    if symbol is None or not str(symbol).strip():
        return np.zeros(ION_FEATURE_DIM, dtype=np.float32)
    try:
        el = Element(str(symbol).strip())
    except Exception:  # noqa: BLE001
        return np.zeros(ION_FEATURE_DIM, dtype=np.float32)

    common_ox = [float(v) for v in getattr(el, "common_oxidation_states", [])]
    max_common_ox = max(common_ox, key=abs) if common_ox else 0.0
    min_ox = min(common_ox) if common_ox else 0.0
    max_ox = max(common_ox) if common_ox else 0.0
    values = [
        _scaled_or_zero(el.Z, 100.0),
        _scaled_or_zero(el.row, 7.0),
        _scaled_or_zero(el.group, 18.0),
        _scaled_or_zero(el.atomic_mass, 250.0),
        _scaled_or_zero(el.atomic_radius, 3.0),
        _scaled_or_zero(el.X, 4.0),
        _scaled_or_zero(max_common_ox, 8.0),
        _scaled_or_zero(max_ox - min_ox, 8.0),
    ]
    return np.asarray(values, dtype=np.float32)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


TARGET_TRANSFORMS = {
    "average_voltage": "identity",
    "capacity_grav": "log1p",
    "capacity_vol": "log1p",
    "energy_grav": "signed_log1p",
    "energy_vol": "signed_log1p",
    "max_delta_volume": "signed_log1p",
    "volume_change": "signed_log1p",
}


def _signed_log1p(y: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.log1p(np.abs(y))


def _signed_expm1(z: np.ndarray) -> np.ndarray:
    return np.sign(z) * np.expm1(np.abs(z))


@dataclass
class TargetScaler:
    target: str
    transform: str
    median: float
    iqr: float

    @classmethod
    def fit(cls, y: np.ndarray, target: str, transform_override: str | None = None) -> "TargetScaler":
        transform = transform_override or TARGET_TRANSFORMS.get(target, "identity")
        z = apply_transform(y.astype(np.float64), transform)
        q25, q75 = np.percentile(z, [25, 75])
        iqr = float(q75 - q25)
        if not np.isfinite(iqr) or iqr <= 1e-12:
            iqr = float(np.std(z) or 1.0)
        return cls(target=target, transform=transform, median=float(np.median(z)), iqr=iqr)

    def transform_values(self, y: np.ndarray) -> np.ndarray:
        z = apply_transform(y.astype(np.float64), self.transform)
        return ((z - self.median) / self.iqr).astype(np.float32)

    def inverse_values(self, z_scaled: np.ndarray) -> np.ndarray:
        z = z_scaled.astype(np.float64) * self.iqr + self.median
        return inverse_transform(z, self.transform)

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "transform": self.transform,
            "median": self.median,
            "iqr": self.iqr,
        }


def apply_transform(y: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        return y
    if transform == "log1p":
        return np.log1p(y)
    if transform == "signed_log1p":
        return _signed_log1p(y)
    raise ValueError(f"Unknown target transform: {transform}")


def inverse_transform(z: np.ndarray, transform: str) -> np.ndarray:
    if transform == "identity":
        return z
    if transform == "log1p":
        return np.expm1(z)
    if transform == "signed_log1p":
        return _signed_expm1(z)
    raise ValueError(f"Unknown target transform: {transform}")

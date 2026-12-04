from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn


def add_official_crystalformer_to_path(path: Path) -> None:
    root = path.resolve()
    if not (root / "models" / "latticeformer.py").exists():
        raise FileNotFoundError(f"Official Crystalformer source not found at {root}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def load_params(param_file: Path, overrides: dict[str, Any] | None = None) -> SimpleNamespace:
    with param_file.open(encoding="utf-8") as handle:
        values = json.load(handle)
    values.update(overrides or {})
    return SimpleNamespace(**values)


def infer_weight_overrides(checkpoint: Path | None) -> dict[str, Any]:
    if checkpoint is None:
        return {}
    name = checkpoint.name.lower()
    overrides: dict[str, Any] = {}
    if "layer7" in name:
        overrides["num_layers"] = 7
    elif "layer4" in name:
        overrides["num_layers"] = 4
    if "bandgap" in name:
        overrides["targets"] = "bandgap"
    elif "e_form" in name or "e-form" in name:
        overrides["targets"] = "e_form"
    return overrides


class CrystalformerEndpointEncoder(nn.Module):
    """Official Crystalformer forward with the pretrained regression head removed."""

    def __init__(
        self,
        official_root: Path = Path("external/crystalformer"),
        param_file: Path = Path("external/crystalformer/params/latticeformer/default.json"),
        checkpoint: Path | None = None,
        use_cuda_code: bool = True,
    ) -> None:
        super().__init__()
        add_official_crystalformer_to_path(official_root)
        from models.latticeformer import Latticeformer

        config_overrides = {
                "targets": "e_form",
                "pretrained_model": None,
                "use_cuda_code": use_cuda_code,
                "ddp": False,
        }
        config_overrides.update(infer_weight_overrides(checkpoint))
        params = load_params(param_file, config_overrides)
        self.model = Latticeformer(params)
        if checkpoint is not None:
            self.load_pretrained_backbone(checkpoint)
        self.model.mlp = nn.Identity()
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def load_pretrained_backbone(self, checkpoint: Path) -> None:
        raw = torch.load(checkpoint, map_location="cpu")
        state = raw.get("state_dict", raw)
        prefixes = ("swa_model.module.", "model.")
        mapped = {}
        for key, value in state.items():
            if key in {"swa_model.n_averaged", "target_std", "target_mean"}:
                continue
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            if key.startswith("mlp."):
                continue
            mapped[key] = value
        result = self.model.load_state_dict(mapped, strict=False)
        unexpected = [key for key in result.unexpected_keys if not key.startswith("mlp.")]
        if unexpected:
            raise RuntimeError(f"Unexpected Crystalformer checkpoint keys: {unexpected[:10]}")

    @torch.no_grad()
    def forward(self, batch: Any) -> torch.Tensor:
        return self.model(batch)


class CrystalformerNativeEnergyPredictor(nn.Module):
    """Official Crystalformer forward with its pretrained formation-energy head kept."""

    def __init__(
        self,
        official_root: Path = Path("external/crystalformer"),
        param_file: Path = Path("external/crystalformer/params/latticeformer/default.json"),
        checkpoint: Path | None = None,
        use_cuda_code: bool = True,
    ) -> None:
        super().__init__()
        add_official_crystalformer_to_path(official_root)
        from models.latticeformer import Latticeformer

        config_overrides = {
            "targets": "e_form",
            "pretrained_model": None,
            "use_cuda_code": use_cuda_code,
            "ddp": False,
        }
        config_overrides.update(infer_weight_overrides(checkpoint))
        params = load_params(param_file, config_overrides)
        self.model = Latticeformer(params)
        if checkpoint is None:
            raise ValueError("Crystalformer native energy prediction requires an e_form checkpoint.")
        self.load_pretrained_energy_model(checkpoint)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def load_pretrained_energy_model(self, checkpoint: Path) -> None:
        raw = torch.load(checkpoint, map_location="cpu")
        state = raw.get("state_dict", raw)
        prefix = "swa_model.module." if any(key.startswith("swa_model.module.") for key in state) else "model."
        mapped = {}
        for key, value in state.items():
            if key.startswith(prefix):
                mapped[key[len(prefix) :]] = value
        result = self.model.load_state_dict(mapped, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(
                "Could not load Crystalformer native energy checkpoint: "
                f"missing={result.missing_keys[:10]}, unexpected={result.unexpected_keys[:10]}"
            )
        target_std = state.get("target_std")
        target_mean = state.get("target_mean")
        if target_std is not None and target_mean is not None:
            target_std = target_std.to(self.model.mlp[-1].weight.device)
            target_mean = target_mean.to(self.model.mlp[-1].weight.device)
            self.model.mlp[-1].load_state_dict(
                {
                    "weight": self.model.mlp[-1].weight * target_std[:, None],
                    "bias": self.model.mlp[-1].bias * target_std + target_mean,
                }
            )

    @torch.no_grad()
    def forward(self, batch: Any) -> torch.Tensor:
        return self.model(batch).squeeze(-1)

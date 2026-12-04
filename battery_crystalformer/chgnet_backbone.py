from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Structure
from torch import nn


def add_official_chgnet_to_path(path: Path) -> None:
    root = path.resolve()
    package_root = root / "chgnet"
    if not (package_root / "model").exists():
        raise FileNotFoundError(
            f"Official CHGNet source not found at {root}. "
            "Clone https://github.com/CederGroupHub/chgnet to external/chgnet first."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _as_embedding(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
    elif isinstance(value, np.ndarray):
        tensor = torch.from_numpy(value)
    elif isinstance(value, (list, tuple)):
        if not value:
            return None
        if len(value) == 1:
            return _as_embedding(value[0])
        tensor = torch.as_tensor(value)
    else:
        return None
    tensor = tensor.float()
    if tensor.ndim == 0:
        return None
    if tensor.ndim > 1:
        tensor = tensor.reshape(-1, tensor.shape[-1]).mean(dim=0)
    return tensor


def _extract_embedding(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        preferred_keys = (
            "crystal_fea",
            "crystal_feas",
            "crystal_feature",
            "crystal_features",
            "embedding",
            "embeddings",
        )
        for key in preferred_keys:
            tensor = _as_embedding(output.get(key))
            if tensor is not None:
                return tensor
        for value in output.values():
            tensor = _as_embedding(value)
            if tensor is not None and tensor.numel() > 1:
                return tensor
    tensor = _as_embedding(output)
    if tensor is not None:
        return tensor
    raise RuntimeError(
        "Could not extract CHGNet crystal embedding from model output. "
        "Use a CHGNet version whose predict_structure supports return_crystal_feas."
    )


class CHGNetEndpointEncoder(nn.Module):
    """Official CHGNet forward as a frozen endpoint embedding extractor."""

    def __init__(
        self,
        official_root: Path = Path("external/chgnet"),
        checkpoint: Path | None = None,
        model_name: str = "0.3.0",
        device: str | None = None,
        use_installed: bool = False,
    ) -> None:
        super().__init__()
        if official_root.exists():
            add_official_chgnet_to_path(official_root)
        elif not use_installed:
            raise FileNotFoundError(
                f"{official_root} does not exist. Clone official CHGNet there, "
                "or pass --use-installed if chgnet is installed in the environment."
            )

        from chgnet.model.model import CHGNet

        if checkpoint is not None:
            if not hasattr(CHGNet, "from_file"):
                raise RuntimeError("This CHGNet source does not provide CHGNet.from_file for custom checkpoints.")
            self.model = CHGNet.from_file(str(checkpoint))
            if device is not None:
                self.model = self.model.to(device)
        else:
            self.model = CHGNet.load(model_name=model_name, use_device=device)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def forward_structure(self, structure: Structure) -> torch.Tensor:
        try:
            output = self.model.predict_structure(structure, task="e", return_crystal_feas=True)
        except TypeError:
            output = self.model.predict_structure(structure, task="e")
        return _extract_embedding(output)


class CHGNetNativeEnergyPredictor(CHGNetEndpointEncoder):
    """Official CHGNet energy head in zero-training evaluation mode."""

    @torch.no_grad()
    def predict_energy_per_atom(self, structure: Structure) -> float:
        output = self.model.predict_structure(structure, task="e")
        if isinstance(output, list):
            if len(output) != 1:
                raise RuntimeError(f"Expected one CHGNet prediction, got {len(output)}")
            output = output[0]
        value = output["e"] if isinstance(output, dict) else output
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().reshape(-1)[0])
        return float(np.asarray(value).reshape(-1)[0])

from __future__ import annotations

import sys
import shutil
import zipfile
import json
import io
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from pymatgen.core import Structure


ALIGNN_MODEL_URLS = {
    "mp_e_form_alignn": "https://figshare.com/ndownloader/files/31458811",
}


def add_official_alignn_to_path(path: Path) -> None:
    root = path.resolve()
    if not (root / "alignn").exists():
        raise FileNotFoundError(
            f"Official ALIGNN source not found at {root}. "
            "Clone https://github.com/usnistgov/alignn to external/alignn first."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _require_alignn(official_root: Path) -> tuple[Any, Any, Any]:
    add_official_alignn_to_path(official_root)
    try:
        from alignn.graphs import Graph
        from alignn.models.alignn import ALIGNN, ALIGNNConfig
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", None)
        if missing == "torchdata.datapipes":
            raise ModuleNotFoundError(
                "DGL imported by ALIGNN requires torchdata.datapipes. "
                "Install torchdata in the active torch2 environment, e.g. "
                "`python -m pip install torchdata==0.7.1`, then rerun the ALIGNN command."
            ) from exc
        raise ModuleNotFoundError(
            "ALIGNN requires its optional runtime dependencies, especially dgl. "
            "Install ALIGNN/DGL in the active torch2 environment before running this backbone."
        ) from exc
    return Graph, ALIGNN, ALIGNNConfig


def _structure_to_jarvis_atoms(structure: Structure) -> Any:
    from jarvis.core.atoms import Atoms

    return Atoms(
        lattice_mat=np.asarray(structure.lattice.matrix, dtype=float).tolist(),
        coords=np.asarray(structure.frac_coords, dtype=float).tolist(),
        elements=[str(site.specie.symbol) for site in structure],
        cartesian=False,
    )


class ALIGNNNativeEnergyPredictor:
    """Official ALIGNN pretrained scalar predictor."""

    def __init__(
        self,
        official_root: Path = Path("external/alignn"),
        model_name: str = "mp_e_form_alignn",
        model_zip: Path | None = None,
        device: str = "cpu",
        cutoff: float = 8.0,
        max_neighbors: int = 12,
    ) -> None:
        self.Graph, ALIGNN, ALIGNNConfig = _require_alignn(official_root)
        self.model_name = model_name
        self.device = _resolve_dgl_device(device)
        self.cutoff = float(cutoff)
        self.max_neighbors = int(max_neighbors)
        if model_zip is not None:
            _install_manual_model_zip(official_root, model_name, model_zip)
        else:
            _install_known_manual_alias(official_root, model_name)
            _remove_bad_cached_zip(official_root, model_name)
        try:
            model_path = _ensure_model_zip(official_root, model_name)
            self.model = _load_alignn_model_from_zip(model_path, ALIGNN, ALIGNNConfig, self.device)
        except (requests.RequestException, OSError, zipfile.BadZipFile) as exc:
            _remove_bad_cached_zip(official_root, model_name)
            raise RuntimeError(_manual_download_message(official_root, model_name, exc)) from exc
        self.model.to(self.device)
        self.model.eval()

    def _graph_tuple(self, structure: Structure) -> list[Any]:
        atoms = _structure_to_jarvis_atoms(structure)
        graph, line_graph = self.Graph.atom_dgl_multigraph(
            atoms,
            cutoff=self.cutoff,
            max_neighbors=self.max_neighbors,
        )
        lattice = torch.as_tensor(np.asarray(atoms.lattice_mat, dtype=np.float32), device=self.device)
        return [graph.to(self.device), line_graph.to(self.device), lattice]

    @torch.no_grad()
    def predict_energy_per_atom(self, structure: Structure) -> float:
        out = self.model(self._graph_tuple(structure))
        return float(out.detach().float().cpu().reshape(-1)[0])


class ALIGNNEndpointEncoder(ALIGNNNativeEnergyPredictor):
    """Frozen official ALIGNN crystal-level endpoint representation extractor."""

    @torch.no_grad()
    def forward_structure(self, structure: Structure) -> np.ndarray:
        captured: list[torch.Tensor] = []

        def hook(_: torch.nn.Module, __: tuple[Any, ...], output: Any) -> None:
            if isinstance(output, torch.Tensor):
                captured.append(output.detach())

        handle = self.model.readout.register_forward_hook(hook)
        try:
            self.model(self._graph_tuple(structure))
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("Could not extract ALIGNN readout embedding.")
        out = captured[-1].detach().float().cpu()
        if out.ndim > 1:
            out = out.reshape(-1, out.shape[-1]).mean(dim=0)
        return out.reshape(-1).numpy().astype(np.float32)


def _model_cache_path(official_root: Path, model_name: str) -> Path:
    return official_root / "alignn" / f"{model_name}.zip"


def _ensure_model_zip(official_root: Path, model_name: str) -> Path:
    path = _model_cache_path(official_root, model_name)
    if path.exists():
        _validate_zip(path)
        return path
    url = ALIGNN_MODEL_URLS.get(model_name)
    if url is None:
        raise RuntimeError(f"No known download URL for ALIGNN model '{model_name}'.")
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    with path.open("wb") as handle:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                handle.write(chunk)
    _validate_zip(path)
    return path


def _load_alignn_model_from_zip(path: Path, alignn_cls: Any, config_cls: Any, device: torch.device) -> torch.nn.Module:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        config_name = next((name for name in names if name.endswith("config.json")), None)
        checkpoint_names = [name for name in names if ("checkpoint_" in name and name.endswith(".pt")) or name.endswith("best_model.pt")]
        if config_name is None or not checkpoint_names:
            raise zipfile.BadZipFile(f"{path} does not contain config.json and checkpoint .pt files.")
        checkpoint_name = sorted(checkpoint_names)[-1]
        config = json.loads(archive.read(config_name))
        model = alignn_cls(config_cls(**config["model"]))
        checkpoint_bytes = archive.read(checkpoint_name)
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    return model


def _install_manual_model_zip(official_root: Path, model_name: str, model_zip: Path) -> None:
    if not model_zip.exists():
        raise FileNotFoundError(f"Manual ALIGNN model zip not found: {model_zip}")
    _validate_zip(model_zip)
    target = _model_cache_path(official_root, model_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if model_zip.resolve() != target.resolve():
        shutil.copy2(model_zip, target)


def _manual_alias_paths(official_root: Path, model_name: str) -> list[Path]:
    aliases = {
        "mp_e_form_alignn": ["mp_e_form_alignnn.zip"],
    }
    return [official_root / "alignn" / name for name in aliases.get(model_name, [])]


def _install_known_manual_alias(official_root: Path, model_name: str) -> None:
    target = _model_cache_path(official_root, model_name)
    if target.exists():
        return
    for alias in _manual_alias_paths(official_root, model_name):
        if alias.exists():
            _install_manual_model_zip(official_root, model_name, alias)
            return


def _manual_download_message(official_root: Path, model_name: str, exc: BaseException) -> str:
    url = ALIGNN_MODEL_URLS.get(model_name, f"See external/alignn/alignn/pretrained.py for model URL of {model_name}.")
    target = _model_cache_path(official_root, model_name)
    return (
        f"Failed to download ALIGNN pretrained model '{model_name}' automatically: {exc}\n\n"
        "Manual fallback:\n"
        f"1. Download this file in a browser or with a stable proxy:\n   {url}\n"
        f"2. Save it as:\n   {target}\n"
        "   If your browser saves it as mp_e_form_alignnn.zip, placing that file in the same folder is also accepted.\n"
        "3. Rerun the same command.\n\n"
        "Alternatively pass an already downloaded zip explicitly:\n"
        f"   --model-zip <path-to-downloaded-zip>\n"
    )


def _validate_zip(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as handle:
            bad_member = handle.testzip()
    except zipfile.BadZipFile as exc:
        raise zipfile.BadZipFile(f"{path} is not a valid zip file.") from exc
    if bad_member is not None:
        raise zipfile.BadZipFile(f"{path} is corrupt at member {bad_member}.")


def _remove_bad_cached_zip(official_root: Path, model_name: str) -> None:
    path = _model_cache_path(official_root, model_name)
    if not path.exists():
        return
    try:
        _validate_zip(path)
    except zipfile.BadZipFile:
        path.unlink(missing_ok=True)


def _resolve_dgl_device(device: str) -> torch.device:
    requested = torch.device(device if torch.cuda.is_available() or not device.startswith("cuda") else "cpu")
    if requested.type != "cuda":
        return requested
    try:
        import dgl

        probe = dgl.graph(([0], [0]))
        probe.to(requested)
        return requested
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "Device API cuda is not enabled" in message or "cuda" in message.lower():
            print(
                "WARNING: requested --device cuda, but installed DGL does not have CUDA enabled. "
                "Falling back ALIGNN to CPU. Install a CUDA-enabled DGL build to run ALIGNN on GPU."
            )
            return torch.device("cpu")
        raise

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Batch


def add_official_matformer_to_path(path: Path) -> None:
    root = path.resolve()
    if not (root / "matformer").exists():
        raise FileNotFoundError(
            f"Official Matformer source not found at {root}. "
            "Clone https://github.com/YKQ98/Matformer to external/matformer first."
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _install_compat_shims() -> None:
    try:
        import multiprocessing.context as mp_context

        if not hasattr(mp_context, "ForkContext"):
            mp_context.ForkContext = type("ForkContext", (), {})  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        import pydantic
        from pydantic_settings import BaseSettings
        import typing
        import pydantic.typing as pydantic_typing

        pydantic.BaseSettings = BaseSettings  # type: ignore[attr-defined]
        pydantic_typing.Literal = typing.Literal  # type: ignore[attr-defined]
    except Exception:
        pass

    try:
        import torch_scatter  # noqa: F401
    except ModuleNotFoundError:
        module = types.ModuleType("torch_scatter")

        def scatter(src: torch.Tensor, index: torch.Tensor, dim: int = 0, reduce: str = "sum", dim_size: int | None = None) -> torch.Tensor:
            from torch_geometric.utils import scatter as pyg_scatter

            return pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

        module.scatter = scatter  # type: ignore[attr-defined]
        module.gather_csr = lambda src, ptr: src.repeat_interleave((ptr[1:] - ptr[:-1]).reshape(-1), dim=0)  # type: ignore[attr-defined]
        module.segment_csr = lambda src, ptr, reduce="sum": torch.stack(  # type: ignore[attr-defined]
            [
                getattr(src[int(ptr[i]) : int(ptr[i + 1])], "sum" if reduce == "sum" else "max")(dim=0).values
                if reduce == "max"
                else src[int(ptr[i]) : int(ptr[i + 1])].sum(dim=0)
                for i in range(max(int(ptr.numel()) - 1, 0))
            ]
        )
        sys.modules["torch_scatter"] = module

    try:
        import torch_sparse  # noqa: F401
    except ModuleNotFoundError:
        module = types.ModuleType("torch_sparse")

        class SparseTensor:  # noqa: D401
            """Compatibility placeholder for Matformer's optional SparseTensor branch."""

            def set_value(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError("SparseTensor compatibility placeholder does not implement set_value.")

        module.SparseTensor = SparseTensor  # type: ignore[attr-defined]
        sys.modules["torch_sparse"] = module


def _load_official_classes(official_root: Path) -> tuple[Any, Any, Any]:
    add_official_matformer_to_path(official_root)
    _install_compat_shims()
    original_script = torch.jit.script
    torch.jit.script = lambda obj=None, *args, **kwargs: obj if obj is not None else (lambda fn: fn)  # type: ignore[assignment]
    try:
        from matformer.graphs import PygGraph
        from matformer.models.pyg_att import Matformer, MatformerConfig
    finally:
        torch.jit.script = original_script  # type: ignore[assignment]

    return Matformer, MatformerConfig, PygGraph


def _structure_to_jarvis_atoms(structure: Structure) -> Any:
    from jarvis.core.atoms import Atoms

    return Atoms(
        lattice_mat=np.asarray(structure.lattice.matrix, dtype=float).tolist(),
        coords=np.asarray(structure.frac_coords, dtype=float).tolist(),
        elements=[str(site.specie.symbol) for site in structure],
        cartesian=False,
    )


def _checkpoint_state(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict"):
            value = payload.get(key)
            if isinstance(value, dict):
                return value
        value = payload.get("model")
        if isinstance(value, dict):
            return value
        if hasattr(value, "state_dict"):
            return value.state_dict()
        if all(isinstance(key, str) for key in payload.keys()):
            tensor_values = [value for value in payload.values() if isinstance(value, torch.Tensor)]
            if tensor_values:
                return payload
    if hasattr(payload, "state_dict"):
        return payload.state_dict()
    raise RuntimeError("Could not find a model state_dict in the Matformer checkpoint.")


def _strip_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = ("module.", "model.")
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


class MatformerNativeEnergyPredictor:
    """Official Matformer predictor for checkpointed scalar crystal properties."""

    def __init__(
        self,
        official_root: Path = Path("external/matformer"),
        checkpoint: Path | None = None,
        device: str = "cpu",
        output_mean: float = 0.0,
        output_std: float = 1.0,
        atom_features: str = "cgcnn",
        cutoff: float = 8.0,
        max_neighbors: int = 12,
        use_canonize: bool = True,
        use_lattice: bool = False,
        use_angle: bool = False,
        node_features: int = 128,
        fc_features: int = 128,
        output_features: int = 1,
    ) -> None:
        if checkpoint is None:
            raise ValueError("Matformer requires --checkpoint for native energy prediction and embedding extraction.")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Matformer checkpoint not found: {checkpoint}")
        Matformer, MatformerConfig, PygGraph = _load_official_classes(official_root)
        self.PygGraph = PygGraph
        self.device = torch.device(device if torch.cuda.is_available() or not device.startswith("cuda") else "cpu")
        self.output_mean = float(output_mean)
        self.output_std = float(output_std)
        self.atom_features = atom_features
        self.cutoff = float(cutoff)
        self.max_neighbors = int(max_neighbors)
        self.use_canonize = bool(use_canonize)
        self.use_lattice = bool(use_lattice)
        self.use_angle = bool(use_angle)
        config = MatformerConfig(
            name="matformer",
            atom_input_features=92 if atom_features == "cgcnn" else 1,
            node_features=int(node_features),
            fc_features=int(fc_features),
            output_features=int(output_features),
            use_angle=bool(use_angle),
            angle_lattice=bool(use_lattice),
        )
        self.model = Matformer(config).to(self.device)
        payload = torch.load(checkpoint, map_location="cpu")
        state = _strip_prefix(_checkpoint_state(payload))
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in Matformer checkpoint: {unexpected[:10]}")
        important_missing = [key for key in missing if not key.startswith("lattice_") and not key.startswith("angle_")]
        if important_missing:
            raise RuntimeError(f"Missing keys in Matformer checkpoint: {important_missing[:10]}")
        self.model.eval()

    def _graph_tuple(self, structure: Structure) -> tuple[Any, Any, torch.Tensor]:
        atoms = _structure_to_jarvis_atoms(structure)
        graph, line_graph = self.PygGraph.atom_dgl_multigraph(
            atoms=atoms,
            cutoff=self.cutoff,
            max_neighbors=self.max_neighbors,
            atom_features=self.atom_features,
            compute_line_graph=True,
            use_canonize=self.use_canonize,
            use_lattice=self.use_lattice,
            use_angle=self.use_angle,
        )
        graph = Batch.from_data_list([graph]).to(self.device)
        line_graph = Batch.from_data_list([line_graph]).to(self.device)
        lattice = torch.as_tensor(np.asarray(atoms.lattice_mat, dtype=np.float32), device=self.device).unsqueeze(0)
        return graph, line_graph, lattice

    @torch.no_grad()
    def predict_energy_per_atom(self, structure: Structure) -> float:
        raw = self.model(self._graph_tuple(structure))
        value = float(raw.detach().float().cpu().reshape(-1)[0])
        return self.output_mean + self.output_std * value


class MatformerEndpointEncoder(MatformerNativeEnergyPredictor):
    """Frozen official Matformer endpoint representation extractor."""

    @torch.no_grad()
    def forward_structure(self, structure: Structure) -> np.ndarray:
        captured: list[torch.Tensor] = []

        def hook(_: torch.nn.Module, __: tuple[Any, ...], output: Any) -> None:
            if isinstance(output, torch.Tensor):
                captured.append(output.detach())

        handle = self.model.fc.register_forward_hook(hook)
        try:
            self.model(self._graph_tuple(structure))
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError("Could not extract Matformer fc embedding.")
        out = captured[-1].detach().float().cpu()
        if out.ndim > 1:
            out = out.reshape(-1, out.shape[-1]).mean(dim=0)
        return out.reshape(-1).numpy().astype(np.float32)

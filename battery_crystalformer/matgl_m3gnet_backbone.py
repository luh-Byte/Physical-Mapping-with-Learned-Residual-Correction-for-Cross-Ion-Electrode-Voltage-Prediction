from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Structure

DEFAULT_M3GNET_EFORM_MODEL = "materialyze/M3GNet-Eform-MP-2018.6.1"
DEFAULT_M3GNET_EFORM_LOCAL_DIR = Path("external/m3gnet/pretrained/M3GNet-Eform-MP-2018.6.1")


def add_optional_matgl_root(path: Path) -> None:
    root = path.resolve()
    if (root / "matgl").exists():
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)


def require_matgl(official_root: Path | None = None) -> Any:
    if official_root is not None and official_root.exists():
        add_optional_matgl_root(official_root)
    try:
        import matgl
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "M3GNet is run through MatGL, the official PyTorch/DGL successor to the old TensorFlow m3gnet repo. "
            "Install matgl and dgl in the active environment, or provide a local MatGL source tree."
        ) from exc
    if hasattr(matgl, "set_backend"):
        matgl.set_backend("DGL")
    try:
        import matgl.utils.io as matgl_io

        matgl_io.PRETRAINED_MODELS_BASE_URL = "https://raw.githubusercontent.com/materialsvirtuallab/matgl/main/pretrained_models/"
    except Exception:
        pass
    return matgl


def resolve_model_path(model_name: str, model_path: Path | None) -> str | Path:
    if model_path is not None:
        return model_path
    if model_name.startswith("materialyze/"):
        local_dir = DEFAULT_M3GNET_EFORM_LOCAL_DIR
        if all((local_dir / name).exists() for name in ("model.pt", "state.pt", "model.json")):
            return local_dir
        try:
            from huggingface_hub import snapshot_download
        except ModuleNotFoundError as exc:
            raise RuntimeError(_manual_download_message(model_name, local_dir)) from exc
        return Path(
            snapshot_download(
                repo_id=model_name,
                local_dir=local_dir,
                allow_patterns=("model.pt", "state.pt", "model.json"),
            )
        )
    return model_name


def _manual_download_message(model_name: str, local_dir: Path) -> str:
    return (
        "Failed to load MatGL/M3GNet model because this HuggingFace model is not available locally "
        "and huggingface_hub is not installed.\n\n"
        "Install automatic downloader:\n"
        "   python -m pip install huggingface_hub\n\n"
        "Or download manually from:\n"
        f"   https://huggingface.co/{model_name}/tree/main\n"
        "Save these files:\n"
        "   model.pt\n"
        "   state.pt\n"
        "   model.json\n"
        "to:\n"
        f"   {local_dir}\n\n"
        "Then rerun with:\n"
        f"   --model-path {local_dir}"
    )


def resolve_dgl_device(device: str) -> torch.device:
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
                "Falling back M3GNet/MatGL to CPU. Install a CUDA-enabled DGL build to run this backbone on GPU."
            )
            return torch.device("cpu")
        raise


def unwrap_model(model: Any) -> Any:
    current = model
    seen: set[int] = set()
    while hasattr(current, "model") and id(current) not in seen:
        seen.add(id(current))
        current = current.model
    return current


def as_scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().reshape(-1)[0])
    return float(np.asarray(value).reshape(-1)[0])


class MatGLM3GNetNativeEnergyPredictor:
    """MatGL/PyTorch M3GNet native energy predictor."""

    def __init__(
        self,
        official_root: Path | None = None,
        model_name: str = DEFAULT_M3GNET_EFORM_MODEL,
        model_path: Path | None = None,
        device: str = "cpu",
    ) -> None:
        matgl = require_matgl(official_root)
        self.model_name = model_name
        self.device = resolve_dgl_device(device)
        load_target = resolve_model_path(model_name, model_path)
        try:
            self.model = matgl.load_model(load_target)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Failed to load MatGL/M3GNet model.\n\n"
                f"Tried: {load_target}\n"
                "Automatic download can fail behind proxies. Manual fallback:\n"
                "1. Download the model folder files from HuggingFace:\n"
                f"   https://huggingface.co/{model_name}/tree/main\n"
                "2. Place model.pt, state.pt, and model.json in a local folder, for example:\n"
                f"   {DEFAULT_M3GNET_EFORM_LOCAL_DIR}\n"
                "3. Rerun with:\n"
                f"   --model-path {DEFAULT_M3GNET_EFORM_LOCAL_DIR}\n\n"
                "If the model cache is stale, also run:\n"
                "   python -c \"import matgl; matgl.clear_cache()\""
            ) from exc
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()
        self.core_model = unwrap_model(self.model)

    @torch.no_grad()
    def predict_energy(self, structure: Structure) -> float:
        if hasattr(self.model, "predict_structure"):
            output = self.model.predict_structure(structure)
        elif hasattr(self.core_model, "predict_structure"):
            output = self.core_model.predict_structure(structure)
        else:
            raise RuntimeError("Loaded MatGL model does not provide predict_structure.")
        return as_scalar(output)


class MatGLM3GNetEndpointEncoder(MatGLM3GNetNativeEnergyPredictor):
    """Frozen MatGL M3GNet endpoint representation extractor."""

    @torch.no_grad()
    def forward_structure(self, structure: Structure) -> np.ndarray:
        captured: list[torch.Tensor] = []

        def hook(_: torch.nn.Module, __: tuple[Any, ...], output: Any) -> None:
            tensor = _best_tensor(output)
            if tensor is not None and tensor.ndim == 2 and tensor.shape[-1] > 1:
                captured.append(tensor.detach())

        handles = []
        for module in self.core_model.modules() if hasattr(self.core_model, "modules") else []:
            name = module.__class__.__name__.lower()
            if "readout" in name or "set2set" in name:
                handles.append(module.register_forward_hook(hook))
        try:
            self.predict_energy(structure)
        finally:
            for handle in handles:
                handle.remove()
        if captured:
            return _to_embedding(captured[-1])
        output = self._try_return_all_layer_output(structure)
        tensor = _best_tensor(output)
        if tensor is not None:
            return _to_embedding(tensor)
        raise RuntimeError(
            "Could not extract a MatGL M3GNet embedding. "
            "Install a MatGL version whose M3GNet exposes readout tensors or return_all_layer_output."
        )

    def _try_return_all_layer_output(self, structure: Structure) -> Any:
        try:
            from matgl.ext.pymatgen import Structure2Graph
        except Exception:
            return None
        element_types = getattr(self.core_model, "element_types", None)
        cutoff = float(getattr(self.core_model, "cutoff", 5.0))
        if element_types is None:
            return None
        converter = Structure2Graph(element_types=tuple(element_types), cutoff=cutoff)
        try:
            graph, state_attr = converter.get_graph(structure)
            graph = graph.to(self.device)
            if isinstance(state_attr, torch.Tensor):
                state_attr = state_attr.to(self.device)
            return self.core_model(graph, state_attr=state_attr, return_all_layer_output=True)
        except Exception:
            return None


def _best_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        tensors = [_best_tensor(item) for item in value.values()]
        tensors = [item for item in tensors if item is not None]
        if tensors:
            return max(tensors, key=lambda item: item.numel())
    if isinstance(value, (list, tuple)):
        tensors = [_best_tensor(item) for item in value]
        tensors = [item for item in tensors if item is not None]
        if tensors:
            return max(tensors, key=lambda item: item.numel())
    return None


def _to_embedding(tensor: torch.Tensor) -> np.ndarray:
    out = tensor.detach().float().cpu()
    if out.ndim == 0:
        out = out.reshape(1)
    if out.ndim > 1:
        out = out.reshape(-1, out.shape[-1]).mean(dim=0)
    return out.numpy().astype(np.float32)

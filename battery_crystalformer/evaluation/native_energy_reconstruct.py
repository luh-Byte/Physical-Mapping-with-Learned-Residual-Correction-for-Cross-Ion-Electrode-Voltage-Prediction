from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from ..alignn_backbone import ALIGNNNativeEnergyPredictor
from ..cache_crystalformer_embeddings import EndpointStructureDataset
from ..chgnet_backbone import CHGNetNativeEnergyPredictor
from ..crystalformer_backbone import CrystalformerNativeEnergyPredictor
from ..data_download.eform_data import voltage_from_eform
from ..matformer_backbone import MatformerNativeEnergyPredictor
from ..matgl_m3gnet_backbone import DEFAULT_M3GNET_EFORM_MODEL, MatGLM3GNetNativeEnergyPredictor
from ..metrics import regression_metrics
from ..train_single_task import load_pairs


def load_endpoint_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_energy_cache(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    ids = [str(value) for value in data["endpoint_ids"]]
    key = "energy" if "energy" in data else "energy_per_atom"
    values = data[key].astype(float)
    return dict(zip(ids, values.tolist(), strict=True))


def save_energy_cache(path: Path, energies: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    endpoint_ids = np.asarray(list(energies.keys()))
    values = np.asarray(list(energies.values()), dtype=np.float64)
    np.savez_compressed(path, endpoint_ids=endpoint_ids, energy=values)


def compute_crystalformer_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    dataset = EndpointStructureDataset(rows, args.official_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = CrystalformerNativeEnergyPredictor(
        official_root=args.official_root,
        param_file=args.param_file,
        checkpoint=args.checkpoint,
        use_cuda_code=not args.no_cuda_code,
    ).to(args.device)
    energies: dict[str, float] = {}
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Crystalformer native energy")):
            start = batch_idx * args.batch_size
            stop = min(start + args.batch_size, len(rows))
            pred = model(batch.to(args.device)).detach().float().cpu().numpy().reshape(-1)
            for row, value in zip(rows[start:stop], pred, strict=True):
                energies[str(row["endpoint_id"])] = float(value)
    return energies


def compute_alignn_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    model = ALIGNNNativeEnergyPredictor(
        official_root=args.official_root,
        model_name=args.model_name,
        model_zip=args.model_zip,
        device=args.device,
        cutoff=args.cutoff,
        max_neighbors=args.max_neighbors,
    )
    energies: dict[str, float] = {}
    for row in tqdm(rows, desc="ALIGNN native energy"):
        structure = Structure.from_dict(row["structure"])
        energies[str(row["endpoint_id"])] = model.predict_energy_per_atom(structure)
    return energies


def compute_chgnet_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    model = CHGNetNativeEnergyPredictor(
        official_root=args.official_root,
        checkpoint=args.checkpoint,
        model_name=args.model_name,
        device=args.device,
        use_installed=args.use_installed,
    )
    energies: dict[str, float] = {}
    for row in tqdm(rows, desc="CHGNet native energy"):
        structure = Structure.from_dict(row["structure"])
        energies[str(row["endpoint_id"])] = model.predict_energy_per_atom(structure)
    return energies


def compute_m3gnet_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    model = MatGLM3GNetNativeEnergyPredictor(
        official_root=args.official_root,
        model_name=args.model_name,
        model_path=args.model_path,
        device=args.device,
    )
    energies: dict[str, float] = {}
    for row in tqdm(rows, desc="M3GNet native energy"):
        structure = Structure.from_dict(row["structure"])
        energies[str(row["endpoint_id"])] = model.predict_energy(structure)
    return energies


def compute_matformer_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    model = MatformerNativeEnergyPredictor(
        official_root=args.official_root,
        checkpoint=args.checkpoint,
        device=args.device,
        output_mean=args.output_mean,
        output_std=args.output_std,
    )
    energies: dict[str, float] = {}
    for row in tqdm(rows, desc="Matformer native energy"):
        structure = Structure.from_dict(row["structure"])
        energies[str(row["endpoint_id"])] = model.predict_energy_per_atom(structure)
    return energies


def compute_energies(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, float]:
    cached = load_energy_cache(args.energy_cache)
    if cached is not None and not args.recompute:
        missing = [str(row["endpoint_id"]) for row in rows if str(row["endpoint_id"]) not in cached]
        if not missing:
            return cached
    if args.backbone == "crystalformer":
        energies = compute_crystalformer_energies(args, rows)
    elif args.backbone == "alignn":
        energies = compute_alignn_energies(args, rows)
    elif args.backbone == "chgnet":
        energies = compute_chgnet_energies(args, rows)
    elif args.backbone == "m3gnet":
        energies = compute_m3gnet_energies(args, rows)
    elif args.backbone == "matformer":
        energies = compute_matformer_energies(args, rows)
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")
    save_energy_cache(args.energy_cache, energies)
    return energies


def endpoint_energy_per_fw(row: dict[str, Any], energy_value: float, endpoint: str, energy_kind: str) -> float:
    if endpoint not in {"charge", "discharge"}:
        raise ValueError(f"Unknown endpoint: {endpoint}")
    if energy_kind in {"formation_energy_per_atom", "total_energy_per_atom"}:
        return float(energy_value) * float(row[f"n_atoms_{endpoint}_per_fw"])
    if energy_kind == "total_energy_per_structure":
        return float(energy_value) / float(row[f"scale_{endpoint}"])
    raise ValueError(f"Unknown energy kind: {energy_kind}")


def reconstruct_row(row: dict[str, Any], endpoint_energy: dict[str, float], energy_kind: str, ion_reference_source: str) -> dict[str, Any]:
    ch_e_atom = endpoint_energy[str(row["charge_endpoint_id"])]
    dis_e_atom = endpoint_energy[str(row["discharge_endpoint_id"])]
    ch_per_fw = endpoint_energy_per_fw(row, ch_e_atom, "charge", energy_kind)
    dis_per_fw = endpoint_energy_per_fw(row, dis_e_atom, "discharge", energy_kind)
    if energy_kind == "formation_energy_per_atom":
        pred_voltage = voltage_from_eform(dis_per_fw, ch_per_fw, int(row["ion_charge_z"]), float(row["delta_x"]))
    elif energy_kind in {"total_energy_per_atom", "total_energy_per_structure"}:
        if ion_reference_source != "mp_entry":
            ion_ref = 0.0
        else:
            if row.get("working_ion_reference_energy_per_atom") is None:
                raise ValueError("total-energy modes need working_ion_reference_energy_per_atom; rebuild eform pairs.")
            ion_ref = float(row["working_ion_reference_energy_per_atom"])
        delta_e = dis_per_fw - ch_per_fw - float(row["delta_x"]) * ion_ref
        pred_voltage = -delta_e / (float(row["ion_charge_z"]) * float(row["delta_x"]))
    else:
        raise ValueError(f"Unknown energy kind: {energy_kind}")
    return {
        "pair_id": row.get("pair_id"),
        "battery_id": row.get("battery_id"),
        "working_ion": row.get("working_ion"),
        "formula_charge": row.get("formula_charge"),
        "formula_discharge": row.get("formula_discharge"),
        "average_voltage_true": float(row["average_voltage"]),
        "average_voltage_pred": float(pred_voltage),
        "average_voltage_error": float(pred_voltage - float(row["average_voltage"])),
        "charge_native_energy": float(ch_e_atom),
        "discharge_native_energy": float(dis_e_atom),
        "charge_native_energy_per_fw": float(ch_per_fw),
        "discharge_native_energy_per_fw": float(dis_per_fw),
        "charge_true_eform_per_atom": float(row["formation_energy_per_atom_charge"]),
        "discharge_true_eform_per_atom": float(row["formation_energy_per_atom_discharge"]),
        "delta_x": float(row["delta_x"]),
        "ion_charge_z": int(row["ion_charge_z"]),
    }


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    config: dict[str, Any] = {}
    if pre_args.config is not None:
        with pre_args.config.open(encoding="utf-8") as handle:
            config = json.load(handle)

    parser = argparse.ArgumentParser(
        description="Zero-training voltage reconstruction from native backbone energy heads.",
        parents=[pre_parser],
    )
    parser.add_argument("--backbone", choices=["crystalformer", "alignn", "chgnet", "m3gnet", "matformer"], default=None)
    parser.add_argument("--pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/native_energy_reconstruct"))
    parser.add_argument("--energy-cache", type=Path, default=None)
    parser.add_argument(
        "--energy-kind",
        choices=["formation_energy_per_atom", "total_energy_per_atom", "total_energy_per_structure"],
        default=None,
    )
    parser.add_argument("--ion-reference-source", choices=["mp_entry", "zero"], default="mp_entry")
    parser.add_argument("--official-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--param-file", type=Path, default=Path("external/crystalformer/params/latticeformer/default.json"))
    parser.add_argument("--model-name", type=str, default="0.3.0")
    parser.add_argument("--model-zip", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--max-neighbors", type=int, default=12)
    parser.add_argument("--output-mean", type=float, default=0.0)
    parser.add_argument("--output-std", type=float, default=1.0)
    parser.add_argument("--use-installed", action="store_true", help="Use installed chgnet package if official-root is absent.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-cuda-code", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.set_defaults(**config)
    args = parser.parse_args(remaining)
    for name in ["pairs", "endpoint_jsonl", "out_dir", "energy_cache", "official_root", "checkpoint", "param_file", "model_zip", "model_path"]:
        value = getattr(args, name, None)
        if value is not None and not isinstance(value, Path):
            setattr(args, name, Path(value))
    args.config = pre_args.config
    if args.backbone is None:
        raise SystemExit("--backbone is required unless provided by --config")

    if args.official_root is None:
        default_roots = {
            "crystalformer": Path("external/crystalformer"),
            "alignn": Path("external/alignn"),
            "chgnet": Path("external/chgnet"),
            "m3gnet": Path("external/matgl"),
            "matformer": Path("external/matformer"),
        }
        args.official_root = default_roots[args.backbone]
    if args.energy_kind is None:
        args.energy_kind = {
            "crystalformer": "formation_energy_per_atom",
            "alignn": "formation_energy_per_atom",
            "chgnet": "total_energy_per_atom",
            "m3gnet": "formation_energy_per_atom",
            "matformer": "formation_energy_per_atom",
        }[args.backbone]
    if args.backbone == "m3gnet" and args.model_name == "0.3.0":
        args.model_name = DEFAULT_M3GNET_EFORM_MODEL
    if args.energy_cache is None:
        args.energy_cache = args.out_dir / args.backbone / "endpoint_native_energy.npz"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    endpoint_rows = load_endpoint_rows(args.endpoint_jsonl)
    if args.limit > 0:
        endpoint_rows = endpoint_rows[: args.limit]
    endpoint_energy = compute_energies(args, endpoint_rows)
    pairs = load_pairs(args.pairs, "average_voltage")
    if args.limit > 0:
        allowed = {str(row["endpoint_id"]) for row in endpoint_rows}
        pairs = [row for row in pairs if row.get("charge_endpoint_id") in allowed and row.get("discharge_endpoint_id") in allowed]
    rows = [
        reconstruct_row(row, endpoint_energy, args.energy_kind, args.ion_reference_source)
        for row in pairs
        if row.get("charge_endpoint_id") in endpoint_energy and row.get("discharge_endpoint_id") in endpoint_energy
    ]
    y_true = np.asarray([row["average_voltage_true"] for row in rows], dtype=float)
    y_pred = np.asarray([row["average_voltage_pred"] for row in rows], dtype=float)
    metrics = regression_metrics(y_true, y_pred) if len(rows) else {"mae": None, "rmse": None, "r2": None, "bias": None}
    payload = {
        "backbone": args.backbone,
        "mode": "native_energy_reconstruct",
        "energy_kind": args.energy_kind,
        "ion_reference_source": args.ion_reference_source,
        "n": len(rows),
        "metrics": metrics,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    out_dir = args.out_dir / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    write_predictions(out_dir / "predictions.csv", rows)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

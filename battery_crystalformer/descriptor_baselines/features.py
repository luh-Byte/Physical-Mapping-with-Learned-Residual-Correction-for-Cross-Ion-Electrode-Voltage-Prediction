from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

import torch


CRYSTAL_SYSTEMS = ["Triclinic", "Monoclinic", "Orthorhombic", "Tetragonal", "Trigonal", "Hexagonal", "Cubic"]
WORKING_IONS = ["Al", "Ca", "Cs", "K", "Li", "Mg", "Na", "Rb", "Y", "Zn"]
FEATURE_MODES = {"cai_official", "cai_strict_basic", "descriptor_basic"}
MODE_ALIASES = {"descriptor_basic": "cai_strict_basic"}
THERMO_KEYWORDS = ("energy", "v_formula", "native", "eform", "capacity", "volume")
TARGET_DERIVED_LEAKAGE_FIELDS = ("capacity_grav", "energy_grav")


@dataclass
class FeatureTable:
    x: np.ndarray
    y: np.ndarray
    names: list[str]
    source_indices: list[int]
    row_ids: list[str]
    working_ions: list[str]


def _load_official_encode_formula():
    path = Path("external/cai_mha_resnet/formulaencoding.py")
    if path.exists():
        spec = importlib.util.spec_from_file_location("cai_formulaencoding", path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.encode_formula
    from battery_crystalformer.descriptor_baselines.cai_mha_resnet.official_formulaencoding_fallback import encode_formula

    return encode_formula


ENCODE_FORMULA = _load_official_encode_formula()


def _numeric(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def _one_hot(value: str | None, vocab: list[str], prefix: str) -> tuple[list[float], list[str]]:
    names = [f"{prefix}_{item}" for item in vocab] + [f"{prefix}_UNKNOWN"]
    vec = [0.0] * len(names)
    if value in vocab:
        vec[vocab.index(value)] = 1.0
    else:
        vec[-1] = 1.0
    return vec, names


def _endpoint_structure(endpoint_id: str, endpoints: dict[str, dict[str, Any]]) -> Structure | None:
    row = endpoints.get(endpoint_id)
    if row is None:
        return None
    try:
        return Structure.from_dict(row["structure"])
    except Exception:
        return None


def _space_group_and_system(
    row: dict[str, Any],
    endpoints: dict[str, dict[str, Any]],
    endpoint_key: str,
    sg_key: str,
    cs_key: str,
) -> tuple[int, str]:
    sg = int(_numeric(row, sg_key, 0.0))
    cs = str(row.get(cs_key) or "")
    if sg > 0 and cs:
        return sg, cs
    structure = _endpoint_structure(str(row.get(endpoint_key)), endpoints)
    if structure is None:
        return max(sg, 0), cs
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
        return int(analyzer.get_space_group_number()), str(analyzer.get_crystal_system()).title()
    except Exception:
        return max(sg, 0), cs


def _space_group_embedding(sg_number: int, embedding_weight: np.ndarray, prefix: str) -> tuple[list[float], list[str]]:
    names = [f"{prefix}_space_group_emb_{i}" for i in range(embedding_weight.shape[1])]
    idx = min(max(int(sg_number) - 1, 0), embedding_weight.shape[0] - 1)
    return embedding_weight[idx].astype(float).tolist(), names


def _formula_features(formula: str | None, prefix: str) -> tuple[list[float], list[str]]:
    vec = np.asarray(ENCODE_FORMULA(formula or ""), dtype=float)
    return vec.tolist(), [f"{prefix}_formula_{i + 1}" for i in range(118)]


def _row_features(
    row: dict[str, Any],
    endpoints: dict[str, dict[str, Any]],
    mode: str,
    endpoint_energy: dict[str, float] | None,
    energy_kind: str,
    ion_reference_source: str,
    embedding_weight: np.ndarray,
) -> tuple[list[float], list[str]] | None:
    values: list[float] = []
    names: list[str] = []

    charge_formula, charge_names = _formula_features(row.get("formula_charge"), "charge")
    discharge_formula, discharge_names = _formula_features(row.get("formula_discharge"), "discharge")
    values.extend(charge_formula + discharge_formula)
    names.extend(charge_names + discharge_names)

    ion_values, ion_names = _one_hot(str(row.get("working_ion")), WORKING_IONS, "working_ion")
    values.extend(ion_values)
    names.extend(ion_names)

    charge_sg, charge_cs = _space_group_and_system(row, endpoints, "charge_endpoint_id", "charge_space_group_number", "charge_crystal_system")
    discharge_sg, discharge_cs = _space_group_and_system(
        row,
        endpoints,
        "discharge_endpoint_id",
        "discharge_space_group_number",
        "discharge_crystal_system",
    )
    charge_sg_values, charge_sg_names = _space_group_embedding(charge_sg, embedding_weight, "charge")
    discharge_sg_values, discharge_sg_names = _space_group_embedding(discharge_sg, embedding_weight, "discharge")
    charge_cs_values, charge_cs_names = _one_hot(charge_cs, CRYSTAL_SYSTEMS, "charge_crystal_system")
    discharge_cs_values, discharge_cs_names = _one_hot(discharge_cs, CRYSTAL_SYSTEMS, "discharge_crystal_system")
    values.extend(charge_sg_values + discharge_sg_values + charge_cs_values + discharge_cs_values)
    names.extend(charge_sg_names + discharge_sg_names + charge_cs_names + discharge_cs_names)

    x_charge = _numeric(row, "x_charge")
    x_discharge = _numeric(row, "x_discharge")
    numeric_values = [
        _numeric(row, "num_steps", x_discharge - x_charge),
        _numeric(row, "capacity_grav"),
        _numeric(row, "energy_grav"),
        charge_sg,
        discharge_sg,
    ]
    numeric_names = ["num_steps", "capacity_grav", "energy_grav", "charge_space_group_number", "discharge_space_group_number"]
    if mode == "cai_strict_basic":
        numeric_values.extend([_numeric(row, "delta_x", x_discharge - x_charge), _numeric(row, "ion_charge_z")])
        numeric_names.extend(["delta_x", "ion_charge_z"])
    values.extend(numeric_values)
    names.extend(numeric_names)

    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.astype(float).tolist(), names


def feature_audit_rows(feature_names: list[str], mode: str) -> list[dict[str, Any]]:
    mode = MODE_ALIASES.get(mode, mode)
    rows = []
    for position, name in enumerate(feature_names):
        official = (
            name.startswith("charge_formula_")
            or name.startswith("discharge_formula_")
            or name.startswith("working_ion_")
            or name.startswith("charge_space_group_emb_")
            or name.startswith("discharge_space_group_emb_")
            or name.startswith("charge_crystal_system_")
            or name.startswith("discharge_crystal_system_")
            or name in {"num_steps", "capacity_grav", "energy_grav", "charge_space_group_number", "discharge_space_group_number"}
        )
        rows.append(
            {
                "feature_mode": mode,
                "position": position,
                "feature": name,
                "source": "official_cai" if official else "project_added",
                "thermo_like": any(key in name.lower() for key in THERMO_KEYWORDS),
            }
        )
    return rows


def expected_feature_audit() -> list[dict[str, Any]]:
    base = []
    base.extend([f"charge_formula_{i + 1}" for i in range(118)])
    base.extend([f"discharge_formula_{i + 1}" for i in range(118)])
    base.extend([f"working_ion_{ion}" for ion in WORKING_IONS] + ["working_ion_UNKNOWN"])
    base.extend([f"charge_space_group_emb_{i}" for i in range(10)])
    base.extend([f"discharge_space_group_emb_{i}" for i in range(10)])
    base.extend([f"charge_crystal_system_{system}" for system in CRYSTAL_SYSTEMS] + ["charge_crystal_system_UNKNOWN"])
    base.extend([f"discharge_crystal_system_{system}" for system in CRYSTAL_SYSTEMS] + ["discharge_crystal_system_UNKNOWN"])
    base.extend(["num_steps", "capacity_grav", "energy_grav", "charge_space_group_number", "discharge_space_group_number"])
    rows: list[dict[str, Any]] = []
    for mode, extra in [
        ("cai_official", []),
        ("cai_strict_basic", ["delta_x", "ion_charge_z"]),
    ]:
        rows.extend(feature_audit_rows(base + extra, mode))
    return rows


def build_feature_table(
    rows: list[dict[str, Any]],
    endpoint_rows: list[dict[str, Any]],
    mode: str,
    endpoint_energy: dict[str, float] | None = None,
    energy_kind: str = "formation_energy_per_atom",
    ion_reference_source: str = "mp_entry",
    target: str = "average_voltage",
    seed: int = 123,
    drop_target_derived_fields: bool = False,
) -> FeatureTable:
    mode = MODE_ALIASES.get(mode, mode)
    if mode not in FEATURE_MODES:
        raise ValueError(f"Unknown descriptor mode: {mode}")
    endpoints = {str(row["endpoint_id"]): row for row in endpoint_rows}
    torch.manual_seed(seed)
    embedding_weight = torch.nn.Embedding(230, 10).weight.detach().cpu().numpy()
    matrix: list[list[float]] = []
    labels: list[float] = []
    source_indices: list[int] = []
    row_ids: list[str] = []
    working_ions: list[str] = []
    feature_names: list[str] | None = None
    for idx, row in enumerate(rows):
        y = _numeric(row, target, float("nan"))
        if not np.isfinite(y):
            continue
        built = _row_features(row, endpoints, mode, endpoint_energy, energy_kind, ion_reference_source, embedding_weight)
        if built is None:
            continue
        values, names = built
        if drop_target_derived_fields:
            keep = [i for i, name in enumerate(names) if name not in TARGET_DERIVED_LEAKAGE_FIELDS]
            values = [values[i] for i in keep]
            names = [names[i] for i in keep]
        if feature_names is None:
            feature_names = names
        matrix.append(values)
        labels.append(float(y))
        source_indices.append(idx)
        row_ids.append(str(row.get("pair_id", idx)))
        working_ions.append(str(row.get("working_ion")))
    if not matrix:
        raise ValueError("No Cai descriptor rows could be built.")
    return FeatureTable(
        x=np.asarray(matrix, dtype=np.float32),
        y=np.asarray(labels, dtype=np.float32),
        names=feature_names or [],
        source_indices=source_indices,
        row_ids=row_ids,
        working_ions=working_ions,
    )


def load_energy_cache_optional(path: Path | None) -> dict[str, float] | None:
    if path is None:
        return None
    data = np.load(path, allow_pickle=False)
    ids = [str(value) for value in data["endpoint_ids"]]
    key = "energy" if "energy" in data else "energy_per_atom"
    return dict(zip(ids, data[key].astype(float).tolist(), strict=True))

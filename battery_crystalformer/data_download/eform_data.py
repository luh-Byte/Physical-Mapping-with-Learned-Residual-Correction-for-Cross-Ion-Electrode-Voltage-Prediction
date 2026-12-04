from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Composition

from .pair_data import TARGET_COLUMNS, endpoint_id, iter_jsonl, write_jsonl
from ..metrics import regression_metrics
from ..structure_io import structure_from_mp_dict, structure_to_jsonable


ION_CHARGE = {
    "Li": 1,
    "Na": 1,
    "K": 1,
    "Rb": 1,
    "Cs": 1,
    "Mg": 2,
    "Ca": 2,
    "Zn": 2,
    "Al": 3,
    "Y": 3,
}


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def composition_dict(formula: str) -> dict[str, float]:
    return {str(el): float(amount) for el, amount in Composition(formula).get_el_amt_dict().items()}


def entry_composition_dict(entry: dict[str, Any], fallback_formula: str | None = None) -> dict[str, float]:
    comp = entry.get("_composition") or {}
    data = comp.get("_data") or {}
    if data:
        return {str(element): float(amount) for element, amount in data.items()}
    if fallback_formula:
        return composition_dict(fallback_formula)
    raise ValueError("entry has no composition")


def framework_scale_from_composition(endpoint: dict[str, float], framework_formula: str, working_ion: str) -> float:
    framework = composition_dict(framework_formula)
    ratios = []
    for element, amount in framework.items():
        if element == working_ion:
            continue
        if amount <= 0:
            continue
        endpoint_amount = endpoint.get(element, 0.0)
        if endpoint_amount <= 0:
            raise ValueError(f"Framework element {element} is missing from endpoint composition")
        ratios.append(endpoint_amount / amount)
    if not ratios:
        raise ValueError(f"No non-ion framework elements for framework_formula={framework_formula}")
    scale = float(np.median(ratios))
    if not np.allclose(ratios, scale, rtol=1e-4, atol=1e-6):
        raise ValueError(f"Endpoint composition is not an integer-like multiple of framework {framework_formula}: {ratios}")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid framework scale {scale}")
    return scale


def framework_scale(endpoint_formula: str, framework_formula: str, working_ion: str) -> float:
    return framework_scale_from_composition(composition_dict(endpoint_formula), framework_formula, working_ion)


def ion_x_from_composition(endpoint: dict[str, float], framework_formula: str, working_ion: str) -> tuple[float, float, float]:
    scale = framework_scale_from_composition(endpoint, framework_formula, working_ion)
    x = endpoint.get(working_ion, 0.0) / scale
    n_atoms_per_fw = sum(endpoint.values()) / scale
    return float(x), float(scale), float(n_atoms_per_fw)


def ion_x(endpoint_formula: str, framework_formula: str, working_ion: str) -> tuple[float, float, float]:
    return ion_x_from_composition(composition_dict(endpoint_formula), framework_formula, working_ion)


def material_id(entry: dict[str, Any]) -> str | None:
    data = entry.get("data") or {}
    value = data.get("material_id") or entry.get("material_id")
    return str(value) if value else None


def entry_energy(entry: dict[str, Any]) -> float:
    value = entry.get("_energy", entry.get("energy"))
    if value is None:
        raise ValueError("entry has no _energy")
    return float(value)


def working_ion_energy_per_atom(voltage_pair: dict[str, Any]) -> float:
    entry = voltage_pair.get("working_ion_entry") or {}
    comp = entry.get("_composition") or {}
    n_atoms = float(comp.get("_n_atoms") or 1.0)
    if n_atoms <= 0:
        raise ValueError("invalid working_ion_entry atom count")
    return entry_energy(entry) / n_atoms


def voltage_from_eform(eform_discharge_per_fw: float, eform_charge_per_fw: float, ion_charge_z: int, delta_x: float) -> float:
    return -float(eform_discharge_per_fw - eform_charge_per_fw) / float(ion_charge_z * delta_x)


def entry_relative_eform_per_fw(
    entry: dict[str, Any],
    formula: str,
    framework_formula: str,
    working_ion: str,
    ion_energy_per_atom: float,
) -> tuple[float, float, float, float]:
    endpoint_comp = entry_composition_dict(entry, formula)
    x, scale, n_atoms_per_fw = ion_x_from_composition(endpoint_comp, framework_formula, working_ion)
    e_per_fw = entry_energy(entry) / scale
    eform_per_fw = e_per_fw - x * ion_energy_per_atom
    eform_per_atom = eform_per_fw / n_atoms_per_fw
    return float(eform_per_atom), float(eform_per_fw), float(scale), float(n_atoms_per_fw)


def load_summary_cache(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return {str(key): float(value) for key, value in payload.items() if value is not None}


def save_summary_cache(path: Path, values: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(values, handle, ensure_ascii=False, indent=2, sort_keys=True)


def fetch_mp_formation_energies(material_ids: Iterable[str], cache_path: Path, env_file: Path) -> dict[str, float]:
    values = load_summary_cache(cache_path)
    missing = sorted({mid for mid in material_ids if mid and mid not in values})
    if not missing:
        return values
    load_env_file(env_file)
    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        raise RuntimeError("MP_API_KEY is required to fetch MP summary formation energies.")
    from mp_api.client import MPRester

    with MPRester(api_key) as mpr:
        for start in range(0, len(missing), 500):
            batch = missing[start : start + 500]
            docs = mpr.materials.summary.search(
                material_ids=batch,
                fields=["material_id", "formation_energy_per_atom"],
            )
            for doc in docs:
                mid = str(getattr(doc, "material_id"))
                fe = getattr(doc, "formation_energy_per_atom", None)
                if fe is not None:
                    values[mid] = float(fe)
    save_summary_cache(cache_path, values)
    return values


def build_eform_records(
    raw_jsonl: Path,
    energy_source: str,
    summary_energies: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []
    endpoints: dict[str, dict[str, Any]] = {}
    stats = {
        "documents_without_voltage_pairs": 0,
        "missing_embedded_voltage_pair_structures": 0,
        "skipped_delta_x_nonpositive": 0,
        "skipped_unknown_ion_charge": 0,
        "skipped_missing_summary_eform": 0,
        "skipped_formula_error": 0,
    }
    skipped: list[dict[str, Any]] = []
    summary_energies = summary_energies or {}

    for doc_idx, doc in enumerate(iter_jsonl(raw_jsonl)):
        voltage_pairs = (doc.get("electrode_object") or {}).get("voltage_pairs") or []
        if not voltage_pairs:
            stats["documents_without_voltage_pairs"] += 1
        for pair_idx, voltage_pair in enumerate(voltage_pairs):
            pair_id = f"{doc.get('battery_id', doc_idx)}::vp{pair_idx}"
            charge_entry = voltage_pair.get("entry_charge") or {}
            discharge_entry = voltage_pair.get("entry_discharge") or {}
            charge_payload = charge_entry.get("_structure")
            discharge_payload = discharge_entry.get("_structure")
            if not charge_payload or not discharge_payload:
                stats["missing_embedded_voltage_pair_structures"] += 1
                skipped.append({"pair_id": pair_id, "reason": "missing_structure"})
                continue
            working_ion = str(doc.get("working_ion") or "").strip()
            if working_ion not in ION_CHARGE:
                stats["skipped_unknown_ion_charge"] += 1
                skipped.append({"pair_id": pair_id, "reason": "unknown_ion_charge", "working_ion": working_ion})
                continue
            formula_charge = charge_entry.get("name") or doc.get("formula_charge")
            formula_discharge = discharge_entry.get("name") or doc.get("formula_discharge")
            framework_formula = voltage_pair.get("framework_formula") or doc.get("framework_formula")
            try:
                charge_comp = entry_composition_dict(charge_entry, formula_charge)
                discharge_comp = entry_composition_dict(discharge_entry, formula_discharge)
                x_charge, scale_charge, n_atoms_charge_per_fw = ion_x_from_composition(charge_comp, framework_formula, working_ion)
                x_discharge, scale_discharge, n_atoms_discharge_per_fw = ion_x_from_composition(discharge_comp, framework_formula, working_ion)
                delta_x = x_discharge - x_charge
            except Exception as exc:  # noqa: BLE001
                stats["skipped_formula_error"] += 1
                skipped.append({"pair_id": pair_id, "reason": "formula_error", "error": str(exc)})
                continue
            if delta_x <= 0:
                stats["skipped_delta_x_nonpositive"] += 1
                skipped.append({"pair_id": pair_id, "reason": "delta_x_nonpositive", "delta_x": delta_x})
                continue

            charge_mid = material_id(charge_entry)
            discharge_mid = material_id(discharge_entry)
            if energy_source == "mp-summary":
                fe_charge = summary_energies.get(str(charge_mid))
                fe_discharge = summary_energies.get(str(discharge_mid))
                if fe_charge is None or fe_discharge is None:
                    stats["skipped_missing_summary_eform"] += 1
                    skipped.append(
                        {
                            "pair_id": pair_id,
                            "reason": "missing_summary_eform",
                            "charge_material_id": charge_mid,
                            "discharge_material_id": discharge_mid,
                        }
                    )
                    continue
                eform_charge_per_fw = float(fe_charge) * n_atoms_charge_per_fw
                eform_discharge_per_fw = float(fe_discharge) * n_atoms_discharge_per_fw
                formation_energy_per_atom_charge = float(fe_charge)
                formation_energy_per_atom_discharge = float(fe_discharge)
            elif energy_source == "entry":
                ion_energy = working_ion_energy_per_atom(voltage_pair)
                formation_energy_per_atom_charge, eform_charge_per_fw, scale_charge, n_atoms_charge_per_fw = entry_relative_eform_per_fw(
                    charge_entry, formula_charge, framework_formula, working_ion, ion_energy
                )
                formation_energy_per_atom_discharge, eform_discharge_per_fw, scale_discharge, n_atoms_discharge_per_fw = entry_relative_eform_per_fw(
                    discharge_entry, formula_discharge, framework_formula, working_ion, ion_energy
                )
            else:
                raise ValueError(f"Unknown energy source: {energy_source}")

            charge = structure_from_mp_dict(charge_payload)
            discharge = structure_from_mp_dict(discharge_payload)
            charge_id = endpoint_id(charge)
            discharge_id = endpoint_id(discharge)
            endpoints.setdefault(charge_id, structure_to_jsonable(charge))
            endpoints.setdefault(discharge_id, structure_to_jsonable(discharge))
            ion_charge_z = ION_CHARGE[working_ion]
            true_eform_voltage = voltage_from_eform(eform_discharge_per_fw, eform_charge_per_fw, ion_charge_z, delta_x)

            record = {
                "pair_id": pair_id,
                "battery_id": doc.get("battery_id"),
                "working_ion": working_ion,
                "battery_formula": doc.get("battery_formula"),
                "formula_charge": formula_charge,
                "formula_discharge": formula_discharge,
                "framework_formula": framework_formula,
                "chemsys": doc.get("chemsys"),
                "group_formula": doc.get("formula_discharge") or doc.get("formula_charge") or doc.get("battery_formula"),
                "charge_endpoint_id": charge_id,
                "discharge_endpoint_id": discharge_id,
                "id_charge": charge_entry.get("entry_id") or doc.get("id_charge"),
                "id_discharge": discharge_entry.get("entry_id") or doc.get("id_discharge"),
                "material_id_charge": charge_mid,
                "material_id_discharge": discharge_mid,
                "pair_matching_method": "electrode_object.voltage_pairs.entry_charge/entry_discharge",
                "formation_energy_source": energy_source,
                "formation_energy_per_atom_charge": formation_energy_per_atom_charge,
                "formation_energy_per_atom_discharge": formation_energy_per_atom_discharge,
                "eform_charge_per_fw": eform_charge_per_fw,
                "eform_discharge_per_fw": eform_discharge_per_fw,
                "x_charge": x_charge,
                "x_discharge": x_discharge,
                "delta_x": delta_x,
                "ion_charge_z": ion_charge_z,
                "working_ion_reference_energy_per_atom": working_ion_energy_per_atom(voltage_pair),
                "scale_charge": scale_charge,
                "scale_discharge": scale_discharge,
                "n_atoms_charge_per_fw": n_atoms_charge_per_fw,
                "n_atoms_discharge_per_fw": n_atoms_discharge_per_fw,
                "true_eform_reconstructed_voltage": true_eform_voltage,
            }
            for target in TARGET_COLUMNS:
                record[target] = voltage_pair.get(target, doc.get(target))
            record["average_voltage"] = voltage_pair.get("voltage", record.get("average_voltage"))
            pairs.append(record)
    return pairs, endpoints, stats, skipped


def write_sanity_report(path: Path, rows: list[dict[str, Any]], skipped: list[dict[str, Any]], stats: dict[str, int], bad_example_count: int) -> dict[str, Any]:
    y_true = np.asarray([float(row["average_voltage"]) for row in rows], dtype=float)
    y_pred = np.asarray([float(row["true_eform_reconstructed_voltage"]) for row in rows], dtype=float)
    metrics = regression_metrics(y_true, y_pred) if len(rows) else {"mae": None, "rmse": None, "r2": None, "bias": None}
    err = y_pred - y_true if len(rows) else np.asarray([])
    if len(rows):
        metrics["error_std"] = float(np.std(err))
        metrics["error_var"] = float(np.var(err))
        metrics["target_std"] = float(np.std(y_true))
        metrics["target_var"] = float(np.var(y_true))
        metrics["pred_std"] = float(np.std(y_pred))
        metrics["pred_var"] = float(np.var(y_pred))
    order = np.argsort(np.abs(err))[::-1][:bad_example_count] if len(rows) else []
    bad_examples = [
        {
            "pair_id": rows[int(idx)].get("pair_id"),
            "working_ion": rows[int(idx)].get("working_ion"),
            "formula_charge": rows[int(idx)].get("formula_charge"),
            "formula_discharge": rows[int(idx)].get("formula_discharge"),
            "average_voltage": float(y_true[int(idx)]),
            "true_eform_reconstructed_voltage": float(y_pred[int(idx)]),
            "error": float(err[int(idx)]),
            "delta_x": rows[int(idx)].get("delta_x"),
            "ion_charge_z": rows[int(idx)].get("ion_charge_z"),
        }
        for idx in order
    ]
    report = {
        "n_pairs": len(rows),
        "metrics": metrics,
        "stats": stats,
        "n_skipped": len(skipped),
        "skipped_examples": skipped[:bad_example_count],
        "bad_examples": bad_examples,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def collect_material_ids(raw_jsonl: Path) -> set[str]:
    material_ids: set[str] = set()
    for doc in iter_jsonl(raw_jsonl):
        for voltage_pair in (doc.get("electrode_object") or {}).get("voltage_pairs") or []:
            for key in ("entry_charge", "entry_discharge"):
                mid = material_id(voltage_pair.get(key) or {})
                if mid:
                    material_ids.add(mid)
    return material_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build eform-labeled paired endpoint records and voltage reconstruction sanity report.")
    parser.add_argument("--raw-jsonl", type=Path, default=Path("data/raw/insertion_electrodes_raw.jsonl"))
    parser.add_argument("--out-pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--out-endpoints", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--sanity-report", type=Path, default=Path("reports/eform/eform_voltage_sanity.json"))
    parser.add_argument("--energy-source", choices=["mp-summary", "entry"], default="mp-summary")
    parser.add_argument("--summary-cache", type=Path, default=Path("data/eform/mp_summary_formation_energy.json"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--bad-example-count", type=int, default=25)
    parser.add_argument("--strict-sanity-mae", type=float, default=None, help="Fail if sanity MAE is above this threshold.")
    args = parser.parse_args()

    summary = None
    if args.energy_source == "mp-summary":
        summary = fetch_mp_formation_energies(collect_material_ids(args.raw_jsonl), args.summary_cache, args.env_file)
    pairs, endpoints, stats, skipped = build_eform_records(args.raw_jsonl, args.energy_source, summary)
    write_jsonl(args.out_pairs, pairs)
    write_jsonl(args.out_endpoints, ({"endpoint_id": key, "structure": value} for key, value in endpoints.items()))
    report = write_sanity_report(args.sanity_report, pairs, skipped, stats, args.bad_example_count)
    print(json.dumps({"pairs": len(pairs), "endpoints": len(endpoints), "sanity": report["metrics"], "stats": stats}, ensure_ascii=False, indent=2))
    if args.strict_sanity_mae is not None and report["metrics"]["mae"] is not None and report["metrics"]["mae"] > args.strict_sanity_mae:
        raise SystemExit(f"eform voltage sanity MAE {report['metrics']['mae']:.6g} exceeds threshold {args.strict_sanity_mae:.6g}")


if __name__ == "__main__":
    main()

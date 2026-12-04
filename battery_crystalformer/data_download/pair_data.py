from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from pymatgen.core import Structure

from ..structure_io import structure_from_mp_dict, structure_to_jsonable


TARGET_COLUMNS = [
    "average_voltage",
    "capacity_grav",
    "capacity_vol",
    "energy_grav",
    "energy_vol",
    "max_delta_volume",
]


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def endpoint_id(structure: Structure) -> str:
    payload = json.dumps(structure.as_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def build_pair_records(raw_jsonl: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, int]]:
    pairs: list[dict[str, Any]] = []
    endpoints: dict[str, dict[str, Any]] = {}
    stats = {"missing_embedded_voltage_pair_structures": 0, "documents_without_voltage_pairs": 0}
    for doc_idx, doc in enumerate(iter_jsonl(raw_jsonl)):
        voltage_pairs = (doc.get("electrode_object") or {}).get("voltage_pairs") or []
        if not voltage_pairs:
            stats["documents_without_voltage_pairs"] += 1
        for pair_idx, voltage_pair in enumerate(voltage_pairs):
            charge_payload = (voltage_pair.get("entry_charge") or {}).get("_structure")
            discharge_payload = (voltage_pair.get("entry_discharge") or {}).get("_structure")
            if not charge_payload or not discharge_payload:
                stats["missing_embedded_voltage_pair_structures"] += 1
                continue
            charge = structure_from_mp_dict(charge_payload)
            discharge = structure_from_mp_dict(discharge_payload)
            charge_id = endpoint_id(charge)
            discharge_id = endpoint_id(discharge)
            endpoints.setdefault(charge_id, structure_to_jsonable(charge))
            endpoints.setdefault(discharge_id, structure_to_jsonable(discharge))

            record = {
                "pair_id": f"{doc.get('battery_id', doc_idx)}::vp{pair_idx}",
                "battery_id": doc.get("battery_id"),
                "working_ion": doc.get("working_ion"),
                "battery_formula": doc.get("battery_formula"),
                "formula_charge": voltage_pair.get("entry_charge", {}).get("name") or doc.get("formula_charge"),
                "formula_discharge": voltage_pair.get("entry_discharge", {}).get("name") or doc.get("formula_discharge"),
                "group_formula": doc.get("formula_discharge") or doc.get("formula_charge") or doc.get("battery_formula"),
                "charge_endpoint_id": charge_id,
                "discharge_endpoint_id": discharge_id,
                "pair_matching_method": "electrode_object.voltage_pairs.entry_charge/entry_discharge",
            }
            for target in TARGET_COLUMNS:
                record[target] = voltage_pair.get(target, doc.get(target))
            record["average_voltage"] = voltage_pair.get("voltage", record.get("average_voltage"))
            pairs.append(record)
    return pairs, endpoints, stats


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build charge/discharge endpoint-pair manifest from MP Battery raw JSONL.")
    parser.add_argument("--raw-jsonl", type=Path, default=Path("data/raw/insertion_electrodes_raw.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/crystalformer"))
    args = parser.parse_args()

    pairs, endpoints, stats = build_pair_records(args.raw_jsonl)
    write_jsonl(args.out_dir / "battery_endpoint_pairs.jsonl", pairs)
    write_jsonl(
        args.out_dir / "endpoint_structures.jsonl",
        ({"endpoint_id": key, "structure": value} for key, value in endpoints.items()),
    )
    print(f"pairs={len(pairs)} endpoints={len(endpoints)}")
    print(json.dumps(stats, ensure_ascii=False))
    print("pair_matching_method=electrode_object.voltage_pairs.entry_charge/entry_discharge")


if __name__ == "__main__":
    main()

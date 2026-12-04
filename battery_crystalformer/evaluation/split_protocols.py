from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Composition
from sklearn.model_selection import KFold


SUPPORTED_SPLITS = {
    "random",
    "group_formula",
    "endpoint_disjoint",
    "framework_disjoint",
    "chemsys_disjoint",
    "leave_one_ion_out",
}


@dataclass
class SplitConfig:
    name: str
    n_folds: int = 5
    seed: int = 42
    target: str = "average_voltage"
    min_val_size: int = 1
    min_group_size: int = 1
    strict_leakage_check: bool = True
    shuffle_groups: bool = True


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def load_records(path: Path, target: str) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get(target)
            if value is None:
                continue
            try:
                if not np.isfinite(float(value)):
                    continue
            except (TypeError, ValueError):
                continue
            rows.append(row)
    return rows


def normalize_formula(formula: Any, warnings: list[dict[str, Any]] | None = None, field: str | None = None) -> str:
    if formula is None:
        return "MISSING"
    text = str(formula).strip()
    if not text:
        return "MISSING"
    try:
        return Composition(text).reduced_formula
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append({"type": "formula_parse_failed", "field": field, "value": text, "error": str(exc)})
        return text


def normalize_chemsys(
    chemsys: Any,
    fallback_formulas: list[Any] | None = None,
    warnings: list[dict[str, Any]] | None = None,
) -> str:
    elements: set[str] = set()
    if chemsys is not None and str(chemsys).strip():
        raw = str(chemsys).strip()
        parts = [part.strip() for part in raw.split("-") if part.strip()]
        if parts:
            return "-".join(sorted(parts))
    for formula in fallback_formulas or []:
        if formula is None or not str(formula).strip():
            continue
        try:
            elements.update(str(el) for el in Composition(str(formula)).elements)
        except Exception as exc:  # noqa: BLE001
            if warnings is not None:
                warnings.append({"type": "chemsys_formula_parse_failed", "value": str(formula), "error": str(exc)})
    return "-".join(sorted(elements)) if elements else "MISSING"


def normalize_material_id(mid: Any) -> str | None:
    if mid is None:
        return None
    text = str(mid).strip()
    if not text:
        return None
    text = re.sub(r"-GGA$", "", text)
    return text


def endpoint_ids(record: dict[str, Any]) -> set[str]:
    charge = (
        record.get("id_charge_material")
        or record.get("id_charge")
        or record.get("charge_endpoint_id")
    )
    discharge = (
        record.get("id_discharge_material")
        or record.get("id_discharge")
        or record.get("discharge_endpoint_id")
    )
    ids = {normalize_material_id(charge), normalize_material_id(discharge)}
    return {eid for eid in ids if eid}


def prepare_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    warnings: list[dict[str, Any]] = []
    prepared = []
    for idx, row in enumerate(records):
        out = dict(row)
        out["_row_index"] = idx
        out["group_formula_norm"] = normalize_formula(row.get("formula_discharge"), warnings, "formula_discharge")
        out["formula_charge_norm"] = normalize_formula(row.get("formula_charge"), warnings, "formula_charge")
        framework = row.get("framework_formula") or row.get("framework") or row.get("formula_charge")
        out["framework_formula_norm"] = normalize_formula(framework, warnings, "framework_formula")
        out["chemsys_norm"] = normalize_chemsys(
            row.get("chemsys"),
            [row.get("formula_charge"), row.get("formula_discharge")],
            warnings,
        )
        out["id_charge_raw"] = row.get("id_charge") or row.get("charge_endpoint_id")
        out["id_discharge_raw"] = row.get("id_discharge") or row.get("discharge_endpoint_id")
        out["id_charge_material"] = normalize_material_id(out["id_charge_raw"])
        out["id_discharge_material"] = normalize_material_id(out["id_discharge_raw"])
        out["endpoint_id_set"] = sorted(endpoint_ids(out))
        prepared.append(out)
    return prepared, warnings


def build_endpoint_components(records: list[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    uf = UnionFind(len(records))
    endpoint_to_first: dict[str, int] = {}
    for idx, row in enumerate(records):
        for eid in endpoint_ids(row):
            if eid in endpoint_to_first:
                uf.union(idx, endpoint_to_first[eid])
            else:
                endpoint_to_first[eid] = idx
    roots = [uf.find(i) for i in range(len(records))]
    root_to_group = {root: f"endpoint_component_{rank}" for rank, root in enumerate(sorted(set(roots)))}
    groups = [root_to_group[root] for root in roots]
    counts = Counter(groups)
    return groups, {
        "num_connected_components": len(counts),
        "largest_component_size": max(counts.values()) if counts else 0,
        "component_size_distribution": describe_values(list(counts.values())),
    }


def build_group_keys(records: list[dict[str, Any]], split_name: str) -> tuple[list[str] | None, str | None, dict[str, Any]]:
    if split_name == "random":
        return None, None, {}
    if split_name == "group_formula":
        return [row["group_formula_norm"] for row in records], "group_formula", {}
    if split_name == "framework_disjoint":
        missing = sum(1 for row in records if row["framework_formula_norm"] == "MISSING")
        return [row["framework_formula_norm"] for row in records], "framework_formula", {
            "framework_formula_missing_count": missing,
            "framework_formula_fallback_rule": "framework_formula -> framework -> formula_charge",
        }
    if split_name == "chemsys_disjoint":
        return [row["chemsys_norm"] for row in records], "chemsys", {}
    if split_name == "endpoint_disjoint":
        groups, meta = build_endpoint_components(records)
        return groups, "endpoint_component", meta
    if split_name == "leave_one_ion_out":
        return [str(row.get("working_ion", "MISSING")) for row in records], "working_ion", {}
    raise ValueError(f"Unsupported split: {split_name}")


def make_splits(records: list[dict[str, Any]], cfg: SplitConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if cfg.name not in SUPPORTED_SPLITS:
        raise ValueError(f"Unsupported split {cfg.name}. Choose from {sorted(SUPPORTED_SPLITS)}")
    indices = np.arange(len(records))
    groups, group_key_used, group_meta = build_group_keys(records, cfg.name)
    folds: list[dict[str, Any]] = []
    if cfg.name == "random":
        splitter = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
        for fold_id, (train_idx, val_idx) in enumerate(splitter.split(indices)):
            folds.append(_fold_dict(fold_id, train_idx.tolist(), val_idx.tolist(), cfg.name, group_key_used))
    elif cfg.name == "leave_one_ion_out":
        assert groups is not None
        for fold_id, ion in enumerate(sorted(set(groups))):
            val_idx = [i for i, group in enumerate(groups) if group == ion]
            train_idx = [i for i, group in enumerate(groups) if group != ion]
            folds.append(_fold_dict(fold_id, train_idx, val_idx, cfg.name, group_key_used, heldout_ion=ion))
    else:
        assert groups is not None
        grouped = defaultdict(list)
        for idx, group in enumerate(groups):
            grouped[group].append(idx)
        items = list(grouped.items())
        if cfg.shuffle_groups:
            rng = random.Random(cfg.seed)
            rng.shuffle(items)
        items.sort(key=lambda item: len(item[1]), reverse=True)
        fold_bins: list[list[int]] = [[] for _ in range(cfg.n_folds)]
        fold_sizes = [0] * cfg.n_folds
        for _, members in items:
            dst = int(np.argmin(fold_sizes))
            fold_bins[dst].extend(members)
            fold_sizes[dst] += len(members)
        all_idx = set(range(len(records)))
        for fold_id, val_idx in enumerate(fold_bins):
            val = sorted(val_idx)
            train = sorted(all_idx - set(val))
            folds.append(_fold_dict(fold_id, train, val, cfg.name, group_key_used))
    meta = {"group_key_used": group_key_used, **group_meta}
    too_small = [fold["fold"] for fold in folds if len(fold["val_indices"]) < cfg.min_val_size]
    if too_small:
        meta["folds_below_min_val_size"] = too_small
        meta["min_val_size"] = cfg.min_val_size
    return folds, meta


def _fold_dict(
    fold_id: int,
    train_idx: list[int],
    val_idx: list[int],
    split_name: str,
    group_key_used: str | None,
    heldout_ion: str | None = None,
) -> dict[str, Any]:
    out = {
        "fold": fold_id,
        "fold_id": fold_id,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "split_name": split_name,
        "group_key_used": group_key_used,
    }
    if heldout_ion is not None:
        out["heldout_ion"] = heldout_ion
    return out


def describe_values(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"min": None, "median": None, "mean": None, "max": None}
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def set_for(records: list[dict[str, Any]], indices: list[int], key: str) -> set[str]:
    if key == "endpoint":
        values: set[str] = set()
        for idx in indices:
            values.update(endpoint_ids(records[idx]))
        return values
    if key == "working_ion":
        return {str(records[idx].get("working_ion", "MISSING")) for idx in indices}
    return {str(records[idx].get(key, "MISSING")) for idx in indices}


def check_leakage(
    records: list[dict[str, Any]],
    folds: list[dict[str, Any]],
    split_name: str,
    target: str | None = None,
) -> dict[str, Any]:
    hard_key = {
        "group_formula": "group_formula_norm",
        "framework_disjoint": "framework_formula_norm",
        "chemsys_disjoint": "chemsys_norm",
        "endpoint_disjoint": "endpoint",
        "leave_one_ion_out": "working_ion",
    }.get(split_name)
    report = {"split_name": split_name, "n_folds": len(folds), "folds": []}
    for fold in folds:
        train_idx = fold["train_indices"]
        val_idx = fold["val_indices"]
        fold_report: dict[str, Any] = {
            "fold": fold["fold"],
            "n_train": len(train_idx),
            "n_val": len(val_idx),
        }
        overlaps = {
            "endpoint": set_for(records, train_idx, "endpoint") & set_for(records, val_idx, "endpoint"),
            "formula_discharge": set_for(records, train_idx, "group_formula_norm") & set_for(records, val_idx, "group_formula_norm"),
            "framework": set_for(records, train_idx, "framework_formula_norm") & set_for(records, val_idx, "framework_formula_norm"),
            "chemsys": set_for(records, train_idx, "chemsys_norm") & set_for(records, val_idx, "chemsys_norm"),
            "working_ion": set_for(records, train_idx, "working_ion") & set_for(records, val_idx, "working_ion"),
        }
        hard_overlap = overlaps.get(hard_key, set()) if hard_key else set()
        fold_report["hard_group_overlap_count"] = len(hard_overlap)
        fold_report["hard_group_overlap_examples"] = sorted(hard_overlap)[:20]
        overlap_keys = {
            "endpoint": "endpoint",
            "formula_discharge": "group_formula_norm",
            "framework": "framework_formula_norm",
            "chemsys": "chemsys_norm",
            "working_ion": "working_ion",
        }
        for name, overlap in overlaps.items():
            train_set = set_for(records, train_idx, overlap_keys[name])
            val_set = set_for(records, val_idx, overlap_keys[name])
            denom = max(1, len(train_set | val_set))
            fold_report[f"{name}_overlap_count"] = len(overlap)
            fold_report[f"{name}_overlap_rate"] = len(overlap) / denom
            fold_report[f"{name}_overlap_examples"] = sorted(overlap)[:20]
        fold_report["working_ion_train_counts"] = dict(Counter(str(records[i].get("working_ion", "MISSING")) for i in train_idx))
        fold_report["working_ion_val_counts"] = dict(Counter(str(records[i].get("working_ion", "MISSING")) for i in val_idx))
        target_name = target or next(
            (
                key
                for key in [
                    "average_voltage",
                    "capacity_grav",
                    "capacity_vol",
                    "energy_grav",
                    "energy_vol",
                    "volume_change",
                    "max_delta_volume",
                ]
                if key in records[0]
            ),
            None,
        )
        if target_name is not None:
            train_y = np.asarray([float(records[i][target_name]) for i in train_idx if records[i].get(target_name) is not None], dtype=float)
            val_y = np.asarray([float(records[i][target_name]) for i in val_idx if records[i].get(target_name) is not None], dtype=float)
            fold_report["target_name"] = target_name
            fold_report["target_train_mean"] = float(np.mean(train_y)) if train_y.size else None
            fold_report["target_train_std"] = float(np.std(train_y)) if train_y.size else None
            fold_report["target_val_mean"] = float(np.mean(val_y)) if val_y.size else None
            fold_report["target_val_std"] = float(np.std(val_y)) if val_y.size else None
        report["folds"].append(fold_report)
    return report


def summarize_split(records: list[dict[str, Any]], folds: list[dict[str, Any]], cfg: SplitConfig, group_meta: dict[str, Any]) -> dict[str, Any]:
    groups, _, _ = build_group_keys(records, cfg.name)
    group_sizes = Counter(groups).values() if groups is not None else []
    stats: dict[str, Any] = {
        "split_name": cfg.name,
        "target": cfg.target,
        "n_samples": len(records),
        "n_groups": len(set(groups)) if groups is not None else None,
        "n_folds": len(folds),
        "group_size": describe_values(list(group_sizes)),
        "groups_below_min_group_size": int(sum(1 for size in group_sizes if size < cfg.min_group_size)) if groups is not None else None,
        "min_group_size": cfg.min_group_size,
        "drop_tiny_groups": False,
        "merge_tiny_groups": False,
        "fold_sizes": [len(fold["val_indices"]) for fold in folds],
        "group_meta": group_meta,
        "target_distribution_by_fold": {},
        "working_ion_distribution_by_fold": {},
    }
    for fold in folds:
        vals = np.asarray([float(records[i][cfg.target]) for i in fold["val_indices"]], dtype=float)
        stats["target_distribution_by_fold"][f"fold_{fold['fold']}"] = {
            "mean": float(np.mean(vals)) if vals.size else None,
            "std": float(np.std(vals)) if vals.size else None,
            "min": float(np.min(vals)) if vals.size else None,
            "max": float(np.max(vals)) if vals.size else None,
        }
        stats["working_ion_distribution_by_fold"][f"fold_{fold['fold']}"] = dict(
            Counter(str(records[i].get("working_ion", "MISSING")) for i in fold["val_indices"])
        )
    return stats


def save_split_artifacts(
    records: list[dict[str, Any]],
    folds: list[dict[str, Any]],
    cfg: SplitConfig,
    group_meta: dict[str, Any],
    warnings: list[dict[str, Any]],
    save_dir: Path,
) -> tuple[Path, Path, Path]:
    save_dir.mkdir(parents=True, exist_ok=True)
    folds_path = save_dir / f"{cfg.name}_folds.json"
    stats_path = save_dir / f"{cfg.name}_stats.json"
    leakage_path = save_dir / f"{cfg.name}_leakage_report.json"
    leakage = check_leakage(records, folds, cfg.name, cfg.target)
    stats = summarize_split(records, folds, cfg, group_meta)
    stats["normalization_warnings"] = warnings[:100]
    with folds_path.open("w", encoding="utf-8") as handle:
        json.dump({"split_name": cfg.name, "folds": folds}, handle, ensure_ascii=False, indent=2)
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    with leakage_path.open("w", encoding="utf-8") as handle:
        json.dump(leakage, handle, ensure_ascii=False, indent=2)
    hard_failures = [fold for fold in leakage["folds"] if fold["hard_group_overlap_count"] > 0]
    if cfg.strict_leakage_check and hard_failures:
        raise RuntimeError(f"Hard leakage detected for split={cfg.name}: {hard_failures[:2]}")
    return folds_path, stats_path, leakage_path

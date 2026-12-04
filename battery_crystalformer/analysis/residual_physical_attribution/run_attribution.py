from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.analysis.local_env import MinimumDistanceNN
from pymatgen.core import Composition, Structure
from scipy import stats


ION_RADII_ANGSTROM = {
    "Li": 0.76,
    "Na": 1.02,
    "K": 1.38,
    "Rb": 1.52,
    "Cs": 1.67,
    "Mg": 0.72,
    "Ca": 1.00,
    "Zn": 0.74,
    "Al": 0.535,
    "Y": 0.90,
}

ION_CATEGORY = {
    "Li": "alkali",
    "Na": "alkali",
    "K": "alkali",
    "Rb": "alkali",
    "Cs": "alkali",
    "Mg": "alkaline_earth",
    "Ca": "alkaline_earth",
    "Zn": "transition_multivalent",
    "Al": "post_transition_multivalent",
    "Y": "rare_earth_multivalent",
}

BACKBONE_ORDER = ["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"]
TARGET_COLUMNS = ["abs_r_formula", "abs_scaled_endpoint_energy_error_difference"]
PRIMARY_FEATURES = [
    "abs_relative_volume_change",
    "abs_delta_volume",
    "abs_delta_density",
    "abs_delta_n_atoms",
    "max_formula_complexity",
    "chemsys_size",
    "n_elements_framework",
    "delta_x",
    "z_delta_x",
    "inv_z_delta_x",
    "ion_radius_angstrom",
    "ion_coord_abs_delta",
    "ion_coord_dis_mean",
    "ion_nn_distance_dis_mean",
    "ion_nn_distance_dis_std",
]
MULTIVARIATE_FEATURES = [
    "abs_relative_volume_change",
    "abs_delta_density",
    "max_formula_complexity",
    "chemsys_size",
    "inv_z_delta_x",
    "ion_coord_abs_delta",
]


@dataclass
class Paths:
    pairs: Path
    structures: Path
    residual_predictions: Path
    energy_error_pairs: Path
    output_dir: Path
    fig_dir: Path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def finite_pair(x: pd.Series, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    xv = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    yv = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(xv) & np.isfinite(yv)
    return xv[mask], yv[mask]


def bh_fdr(p_values: list[float]) -> list[float]:
    p = np.asarray([1.0 if not np.isfinite(v) else max(0.0, min(1.0, float(v))) for v in p_values], dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        value = p[idx] * n / float(rank + 1)
        prev = min(prev, value)
        q[idx] = min(prev, 1.0)
    return q.tolist()


def bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, method: str, rng: np.random.Generator, n_resamples: int) -> tuple[float, float]:
    if len(x) < 8 or n_resamples <= 0:
        return (np.nan, np.nan)
    vals: list[float] = []
    n = len(x)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]
        yb = y[idx]
        if np.nanstd(xb) == 0 or np.nanstd(yb) == 0:
            continue
        if method == "spearman":
            val = stats.spearmanr(xb, yb).statistic
        else:
            val = stats.pearsonr(xb, yb).statistic
        if np.isfinite(val):
            vals.append(float(val))
    if len(vals) < 10:
        return (np.nan, np.nan)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def rank_residualize_by_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(values, method="average")
    out = ranks.astype(float)
    for group in pd.unique(groups):
        mask = groups == group
        out[mask] -= float(np.mean(out[mask]))
    return out


def parse_comp(formula: str | None) -> Composition | None:
    if not formula:
        return None
    try:
        return Composition(str(formula))
    except Exception:
        return None


def num_elements(formula: str | None) -> float:
    comp = parse_comp(formula)
    return float(len(comp.elements)) if comp is not None else np.nan


def reduced_formula(formula: str | None) -> str | None:
    comp = parse_comp(formula)
    return comp.reduced_formula if comp is not None else None


def density(structure: Structure) -> float:
    try:
        return float(structure.density)
    except Exception:
        return np.nan


def formula_complexity(structure: Structure) -> int:
    return len(structure.composition.elements)


def ion_site_indices(structure: Structure, ion: str) -> list[int]:
    out: list[int] = []
    for idx, site in enumerate(structure.sites):
        if any(str(el) == ion for el in site.species.as_dict()):
            out.append(idx)
    return out


def coordination_features(
    structure: Structure,
    ion: str,
    nn: MinimumDistanceNN,
) -> dict[str, Any]:
    indices = ion_site_indices(structure, ion)
    if not indices:
        return {
            "coord_mean": np.nan,
            "coord_count": 0,
            "nn_dist_mean": np.nan,
            "nn_dist_std": np.nan,
            "reason": "no_working_ion_sites",
        }
    coords: list[float] = []
    distances: list[float] = []
    failed = 0
    for idx in indices:
        try:
            infos = nn.get_nn_info(structure, idx)
            coords.append(float(len(infos)))
            for info in infos:
                site = info.get("site")
                if site is not None:
                    distances.append(float(structure[idx].distance(site)))
        except Exception:
            failed += 1
    if not coords:
        return {
            "coord_mean": np.nan,
            "coord_count": len(indices),
            "nn_dist_mean": np.nan,
            "nn_dist_std": np.nan,
            "reason": "neighbor_analysis_failed",
        }
    return {
        "coord_mean": float(np.mean(coords)),
        "coord_count": len(indices),
        "nn_dist_mean": float(np.mean(distances)) if distances else np.nan,
        "nn_dist_std": float(np.std(distances)) if distances else np.nan,
        "reason": "ok" if failed == 0 else f"partial_neighbor_failures:{failed}",
    }


def load_structures(path: Path) -> tuple[dict[str, Structure], dict[str, str]]:
    structures: dict[str, Structure] = {}
    failures: dict[str, str] = {}
    for row in load_jsonl(path):
        endpoint_id = str(row.get("endpoint_id"))
        try:
            structures[endpoint_id] = Structure.from_dict(row["structure"])
        except Exception as exc:  # noqa: BLE001
            failures[endpoint_id] = str(exc)
    return structures, failures


def compute_pair_features(paths: Paths, coordination: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    pair_rows = load_jsonl(paths.pairs)
    structures, structure_failures = load_structures(paths.structures)
    nn = MinimumDistanceNN(cutoff=4.0) if coordination else None
    coord_cache: dict[tuple[str, str], dict[str, Any]] = {}
    feature_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    drop_counts: Counter[str] = Counter()

    for row in pair_rows:
        pair_id = str(row.get("pair_id"))
        charge_id = str(row.get("charge_endpoint_id"))
        discharge_id = str(row.get("discharge_endpoint_id"))
        ion = str(row.get("working_ion"))
        base_audit = {
            "pair_id": pair_id,
            "charge_endpoint_id": charge_id,
            "discharge_endpoint_id": discharge_id,
            "working_ion": ion,
        }
        if charge_id not in structures:
            reason = "missing_charge_structure"
            drop_counts[reason] += 1
            audit_rows.append({**base_audit, "status": "dropped", "drop_reason": reason})
            continue
        if discharge_id not in structures:
            reason = "missing_discharge_structure"
            drop_counts[reason] += 1
            audit_rows.append({**base_audit, "status": "dropped", "drop_reason": reason})
            continue
        ch = structures[charge_id]
        dis = structures[discharge_id]
        try:
            v_ch = float(ch.volume)
            v_dis = float(dis.volume)
            delta_volume = v_dis - v_ch
            rel_volume = delta_volume / v_ch if v_ch else np.nan
            n_atoms_ch = float(len(ch))
            n_atoms_dis = float(len(dis))
            density_ch = density(ch)
            density_dis = density(dis)
            z = float(row.get("ion_charge_z", np.nan))
            delta_x = float(row.get("delta_x", np.nan))
            z_delta_x = z * delta_x if np.isfinite(z) and np.isfinite(delta_x) else np.nan
            inv_z_delta_x = 1.0 / z_delta_x if np.isfinite(z_delta_x) and z_delta_x != 0 else np.nan
            framework_formula = row.get("framework_formula")

            feature = {
                "pair_id": pair_id,
                "charge_endpoint_id": charge_id,
                "discharge_endpoint_id": discharge_id,
                "working_ion": ion,
                "working_ion_charge": z,
                "ion_radius_angstrom": ION_RADII_ANGSTROM.get(ion, np.nan),
                "ion_group_category": ION_CATEGORY.get(ion, "unknown"),
                "delta_x": delta_x,
                "z_delta_x": z_delta_x,
                "inv_z_delta_x": inv_z_delta_x,
                "V_ch": v_ch,
                "V_dis": v_dis,
                "delta_volume": delta_volume,
                "abs_delta_volume": abs(delta_volume),
                "relative_volume_change": rel_volume,
                "abs_relative_volume_change": abs(rel_volume) if np.isfinite(rel_volume) else np.nan,
                "n_atoms_ch": n_atoms_ch,
                "n_atoms_dis": n_atoms_dis,
                "delta_n_atoms": n_atoms_dis - n_atoms_ch,
                "abs_delta_n_atoms": abs(n_atoms_dis - n_atoms_ch),
                "density_ch": density_ch,
                "density_dis": density_dis,
                "delta_density": density_dis - density_ch if np.isfinite(density_ch) and np.isfinite(density_dis) else np.nan,
                "abs_delta_density": abs(density_dis - density_ch) if np.isfinite(density_ch) and np.isfinite(density_dis) else np.nan,
                "atoms_per_formula_unit_ch": float(row.get("n_atoms_charge_per_fw", np.nan)),
                "atoms_per_formula_unit_dis": float(row.get("n_atoms_discharge_per_fw", np.nan)),
                "formula_complexity_ch": formula_complexity(ch),
                "formula_complexity_dis": formula_complexity(dis),
                "max_formula_complexity": max(formula_complexity(ch), formula_complexity(dis)),
                "chemsys_size": len(set(str(el) for el in ch.composition.elements) | set(str(el) for el in dis.composition.elements)),
                "formula_charge_reduced": reduced_formula(row.get("formula_charge")),
                "formula_discharge_reduced": reduced_formula(row.get("formula_discharge")),
                "framework_formula": framework_formula,
                "n_elements_charge_formula": num_elements(row.get("formula_charge")),
                "n_elements_discharge_formula": num_elements(row.get("formula_discharge")),
                "n_elements_framework": num_elements(framework_formula),
                "feature_status": "ok",
            }
            coord_reasons = []
            if nn is not None:
                for endpoint_label, endpoint_id, structure in [("ch", charge_id, ch), ("dis", discharge_id, dis)]:
                    key = (endpoint_id, ion)
                    if key not in coord_cache:
                        coord_cache[key] = coordination_features(structure, ion, nn)
                    cf = coord_cache[key]
                    feature[f"ion_coord_{endpoint_label}_mean"] = cf["coord_mean"]
                    feature[f"ion_coord_{endpoint_label}_count"] = cf["coord_count"]
                    feature[f"ion_nn_distance_{endpoint_label}_mean"] = cf["nn_dist_mean"]
                    feature[f"ion_nn_distance_{endpoint_label}_std"] = cf["nn_dist_std"]
                    feature[f"ion_coord_{endpoint_label}_reason"] = cf["reason"]
                    coord_reasons.append(f"{endpoint_label}:{cf['reason']}")
                feature["ion_coord_delta"] = (
                    feature["ion_coord_dis_mean"] - feature["ion_coord_ch_mean"]
                    if np.isfinite(feature["ion_coord_ch_mean"]) and np.isfinite(feature["ion_coord_dis_mean"])
                    else np.nan
                )
                feature["ion_coord_abs_delta"] = abs(feature["ion_coord_delta"]) if np.isfinite(feature["ion_coord_delta"]) else np.nan
                feature["ion_nn_distance_delta_mean"] = (
                    feature["ion_nn_distance_dis_mean"] - feature["ion_nn_distance_ch_mean"]
                    if np.isfinite(feature["ion_nn_distance_ch_mean"]) and np.isfinite(feature["ion_nn_distance_dis_mean"])
                    else np.nan
                )
                feature["ion_nn_distance_abs_delta_mean"] = (
                    abs(feature["ion_nn_distance_delta_mean"]) if np.isfinite(feature["ion_nn_distance_delta_mean"]) else np.nan
                )
                feature["ion_coord_method"] = "MinimumDistanceNN(cutoff=4.0)"
                feature["coordination_audit_reason"] = ";".join(coord_reasons)
            else:
                for col in [
                    "ion_coord_ch_mean",
                    "ion_coord_dis_mean",
                    "ion_coord_delta",
                    "ion_coord_abs_delta",
                    "ion_coord_ch_count",
                    "ion_coord_dis_count",
                    "ion_nn_distance_ch_mean",
                    "ion_nn_distance_dis_mean",
                    "ion_nn_distance_delta_mean",
                    "ion_nn_distance_abs_delta_mean",
                ]:
                    feature[col] = np.nan
                feature["ion_coord_method"] = "disabled"
                feature["coordination_audit_reason"] = "disabled"
            feature_rows.append(feature)
            audit_rows.append({**base_audit, "status": "ok", "drop_reason": ""})
        except Exception as exc:  # noqa: BLE001
            reason = f"feature_exception:{type(exc).__name__}"
            drop_counts[reason] += 1
            audit_rows.append({**base_audit, "status": "dropped", "drop_reason": reason, "error": str(exc)})

    feature_df = pd.DataFrame(feature_rows)
    audit_df = pd.DataFrame(audit_rows)
    summary = {
        "input_pairs": len(pair_rows),
        "successfully_featurized_pairs": len(feature_df),
        "dropped_pairs": len(pair_rows) - len(feature_df),
        "drop_reason_counts": dict(drop_counts),
        "structure_parse_failures": len(structure_failures),
    }
    for key, value in summary.items():
        if key != "drop_reason_counts":
            audit_df[key] = value
    return feature_df, audit_df, summary


def align_targets(paths: Paths, features: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    feature_ids = set(features["pair_id"])
    residual = pd.read_parquet(paths.residual_predictions)
    energy = pd.read_parquet(paths.energy_error_pairs)

    # Use one formula residual per pair/backbone from the all-pair energy propagation table.
    energy = energy.copy()
    energy["abs_r_formula"] = energy["formula_residual"].abs()
    if "scaled_energy_error_difference" in energy.columns:
        energy["scaled_endpoint_energy_error_difference"] = energy["scaled_energy_error_difference"]
    elif "endpoint_error_diff_scaled" in energy.columns:
        energy["scaled_endpoint_energy_error_difference"] = energy["endpoint_error_diff_scaled"]
    elif "propagated_error" in energy.columns:
        energy["scaled_endpoint_energy_error_difference"] = energy["propagated_error"]
    else:
        energy["scaled_endpoint_energy_error_difference"] = np.nan
    energy["abs_scaled_endpoint_energy_error_difference"] = energy["scaled_endpoint_energy_error_difference"].abs()
    keep_cols = [
        "pair_id",
        "backbone",
        "split",
        "fold_id",
        "working_ion",
        "formula_residual",
        "abs_r_formula",
        "scaled_endpoint_energy_error_difference",
        "abs_scaled_endpoint_energy_error_difference",
        "energy_type",
        "reference_source",
    ]
    target = energy[keep_cols].rename(columns={"formula_residual": "r_formula"})
    target = target[target["pair_id"].isin(feature_ids)].copy()
    audit: dict[str, Any] = {
        "residual_predictions_rows": int(len(residual)),
        "energy_error_rows": int(len(energy)),
        "target_rows_after_feature_alignment": int(len(target)),
        "feature_pair_ids": int(len(feature_ids)),
        "backbone_success_counts": {},
        "missing_pair_ids_by_backbone": {},
        "keeps_7620_pair_universe": bool(len(feature_ids) == 7620),
    }
    for backbone in BACKBONE_ORDER:
        sub = target[target["backbone"] == backbone]
        ids = set(sub["pair_id"])
        audit["backbone_success_counts"][backbone] = int(len(ids))
        missing = sorted(feature_ids - ids)
        audit["missing_pair_ids_by_backbone"][backbone] = missing[:50]
    return target, audit


def numeric_feature_columns(features: pd.DataFrame) -> list[str]:
    blocked = {"pair_id"}
    cols = []
    for col in features.columns:
        if col in blocked:
            continue
        if pd.api.types.is_numeric_dtype(features[col]):
            valid = pd.to_numeric(features[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if len(valid) >= 30 and valid.nunique() > 1:
                cols.append(col)
    return cols


def spearman_table(df: pd.DataFrame, features: list[str], rng: np.random.Generator, n_bootstrap: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = [(b, df[df["backbone"] == b]) for b in BACKBONE_ORDER]
    groups.append(("Pooled", df))
    for backbone, group in groups:
        for target in TARGET_COLUMNS:
            for feature in features:
                x, y = finite_pair(group[feature], group[target])
                if len(x) < 30 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
                    rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(x), "spearman_rho": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan})
                    continue
                res = stats.spearmanr(x, y)
                lo, hi = bootstrap_corr_ci(x, y, "spearman", rng, n_bootstrap)
                rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(x), "spearman_rho": float(res.statistic), "p_value": float(res.pvalue), "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    for (backbone, target), idx in out.groupby(["backbone", "target"]).groups.items():
        out.loc[idx, "q_value"] = bh_fdr(out.loc[idx, "p_value"].tolist())
    return out


def partial_table(df: pd.DataFrame, features: list[str], rng: np.random.Generator, n_bootstrap: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groups = [(b, df[df["backbone"] == b]) for b in BACKBONE_ORDER]
    groups.append(("Pooled", df))
    for backbone, group in groups:
        for target in TARGET_COLUMNS:
            for feature in features:
                sub = group[[feature, target, "working_ion"]].copy()
                sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
                sub[target] = pd.to_numeric(sub[target], errors="coerce")
                sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
                if len(sub) < 30 or sub[feature].nunique() <= 1 or sub[target].nunique() <= 1:
                    rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(sub), "partial_r": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan})
                    continue
                xr = rank_residualize_by_group(sub[feature].to_numpy(float), sub["working_ion"].to_numpy())
                yr = rank_residualize_by_group(sub[target].to_numpy(float), sub["working_ion"].to_numpy())
                if np.nanstd(xr) == 0 or np.nanstd(yr) == 0:
                    rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(sub), "partial_r": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan})
                    continue
                res = stats.pearsonr(xr, yr)
                lo, hi = bootstrap_corr_ci(xr, yr, "pearson", rng, n_bootstrap)
                rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(sub), "partial_r": float(res.statistic), "p_value": float(res.pvalue), "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    for (backbone, target), idx in out.groupby(["backbone", "target"]).groups.items():
        out.loc[idx, "q_value"] = bh_fdr(out.loc[idx, "p_value"].tolist())
    return out


def design_matrix(sub: pd.DataFrame, feature_cols: list[str], standardize: bool = False, standardize_y: str | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y = sub[standardize_y].to_numpy(float) if standardize_y else None
    cols = [np.ones(len(sub))]
    names = ["Intercept"]
    for feature in feature_cols:
        x = sub[feature].to_numpy(float)
        if standardize:
            sd = np.std(x)
            x = (x - np.mean(x)) / sd if sd > 0 else x * 0.0
        cols.append(x)
        names.append(feature)
    ions = pd.get_dummies(sub["working_ion"], prefix="ion", drop_first=True, dtype=float)
    for col in ions.columns:
        cols.append(ions[col].to_numpy(float))
        names.append(str(col))
    return np.column_stack(cols), y if y is not None else np.empty(len(sub)), names


def ols_fit(y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    n, p = x.shape
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    resid = y - pred
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - p, 1) if np.isfinite(r2) and n > p else np.nan
    sigma2 = sse / max(n - p, 1)
    try:
        cov = sigma2 * np.linalg.pinv(x.T @ x)
        se = np.sqrt(np.diag(cov))
        t = beta / se
        pvals = 2 * stats.t.sf(np.abs(t), df=max(n - p, 1))
    except Exception:
        se = np.full(p, np.nan)
        pvals = np.full(p, np.nan)
    return {"beta": beta, "se": se, "pvals": pvals, "r2": r2, "adj_r2": adj_r2, "n": n, "p": p}


def fixed_effect_tables(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    multi_rows: list[dict[str, Any]] = []
    groups = [(b, df[df["backbone"] == b]) for b in BACKBONE_ORDER]
    groups.append(("Pooled", df))
    for backbone, group in groups:
        for target in TARGET_COLUMNS:
            base = group[[target, "working_ion"]].copy()
            base[target] = pd.to_numeric(base[target], errors="coerce")
            base = base.replace([np.inf, -np.inf], np.nan).dropna()
            x_base, _, _ = design_matrix(base.assign(dummy=0.0), [], standardize=False, standardize_y=target)
            base_fit = ols_fit(base[target].to_numpy(float), x_base)
            base_adj = base_fit["adj_r2"]
            for feature in features:
                sub = group[[target, "working_ion", feature]].copy()
                sub[target] = pd.to_numeric(sub[target], errors="coerce")
                sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
                sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
                if len(sub) < 30 or sub[feature].nunique() <= 1:
                    rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(sub), "coefficient": np.nan, "standardized_coefficient": np.nan, "p_value": np.nan, "adjusted_r2": np.nan, "delta_adjusted_r2_vs_ion_only": np.nan})
                    continue
                x, _, names = design_matrix(sub, [feature], standardize=False, standardize_y=target)
                fit = ols_fit(sub[target].to_numpy(float), x)
                yz = sub[target].to_numpy(float)
                yz = (yz - yz.mean()) / yz.std() if yz.std() > 0 else yz * 0.0
                xs, _, _ = design_matrix(sub, [feature], standardize=True, standardize_y=target)
                fit_std = ols_fit(yz, xs)
                rows.append({
                    "backbone": backbone,
                    "target": target,
                    "feature": feature,
                    "n_valid": int(len(sub)),
                    "coefficient": float(fit["beta"][1]),
                    "standardized_coefficient": float(fit_std["beta"][1]),
                    "p_value": float(fit["pvals"][1]),
                    "adjusted_r2": float(fit["adj_r2"]),
                    "delta_adjusted_r2_vs_ion_only": float(fit["adj_r2"] - base_adj) if np.isfinite(base_adj) and np.isfinite(fit["adj_r2"]) else np.nan,
                })

            available = [f for f in MULTIVARIATE_FEATURES if f in group.columns]
            sub = group[[target, "working_ion", *available]].copy()
            for col in [target, *available]:
                sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
            used = [f for f in available if f in sub.columns and sub[f].nunique() > 1]
            if len(sub) >= 50 and used:
                numeric = sub[used].copy()
                corr = numeric.corr().abs()
                corr_vals = corr.where(~np.eye(len(corr), dtype=bool)).to_numpy(dtype=float)
                max_abs_corr = float(np.nanmax(corr_vals)) if corr_vals.size else np.nan
                vif_values: dict[str, float] = {}
                for feature in used:
                    others = [f for f in used if f != feature]
                    if not others:
                        vif_values[feature] = 1.0
                        continue
                    vx = numeric[feature].to_numpy(float)
                    ox = np.column_stack([np.ones(len(numeric)), numeric[others].to_numpy(float)])
                    fit_vif = ols_fit(vx, ox)
                    r2_vif = fit_vif["r2"]
                    vif_values[feature] = float(1.0 / max(1.0 - r2_vif, 1e-12)) if np.isfinite(r2_vif) else np.nan
                max_vif = float(np.nanmax(list(vif_values.values()))) if vif_values else np.nan
                x, _, names = design_matrix(sub, used, standardize=True, standardize_y=target)
                y = sub[target].to_numpy(float)
                fit = ols_fit(y, x)
                folds = np.array_split(np.arange(len(sub)), 5)
                r2_vals = []
                for fold in folds:
                    train = np.setdiff1d(np.arange(len(sub)), fold)
                    if len(fold) == 0:
                        continue
                    beta, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
                    pred = x[fold] @ beta
                    yy = y[fold]
                    sst = np.sum((yy - yy.mean()) ** 2)
                    r2_vals.append(float(1 - np.sum((yy - pred) ** 2) / sst) if sst > 0 else np.nan)
                multi_rows.append({
                    "backbone": backbone,
                    "target": target,
                    "n_valid": int(len(sub)),
                    "features": ";".join(used),
                    "adjusted_r2": float(fit["adj_r2"]),
                    "cv_r2_mean": float(np.nanmean(r2_vals)) if r2_vals else np.nan,
                    "cv_r2_std": float(np.nanstd(r2_vals)) if r2_vals else np.nan,
                    "max_abs_feature_correlation": max_abs_corr,
                    "max_vif": max_vif,
                    "vif_by_feature": json.dumps(vif_values, ensure_ascii=False),
                })
            else:
                multi_rows.append({"backbone": backbone, "target": target, "n_valid": int(len(sub)), "features": ";".join(used), "adjusted_r2": np.nan, "cv_r2_mean": np.nan, "cv_r2_std": np.nan, "max_abs_feature_correlation": np.nan, "max_vif": np.nan, "vif_by_feature": "{}"})
    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    for (backbone, target), idx in out.groupby(["backbone", "target"]).groups.items():
        out.loc[idx, "q_value"] = bh_fdr(out.loc[idx, "p_value"].tolist())
    return out, pd.DataFrame(multi_rows)


def permutation_top(partial: pd.DataFrame, df: pd.DataFrame, rng: np.random.Generator, n_perm: int, n_bootstrap: int) -> pd.DataFrame:
    top = partial.dropna(subset=["partial_r"]).copy()
    top = top.sort_values("partial_r", key=lambda s: s.abs(), ascending=False).head(10)
    rows: list[dict[str, Any]] = []
    for _, row in top.iterrows():
        backbone = row["backbone"]
        group = df if backbone == "Pooled" else df[df["backbone"] == backbone]
        feature = row["feature"]
        target = row["target"]
        sub = group[[feature, target, "working_ion"]].copy()
        sub[feature] = pd.to_numeric(sub[feature], errors="coerce")
        sub[target] = pd.to_numeric(sub[target], errors="coerce")
        sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
        xr = rank_residualize_by_group(sub[feature].to_numpy(float), sub["working_ion"].to_numpy())
        yr = rank_residualize_by_group(sub[target].to_numpy(float), sub["working_ion"].to_numpy())
        observed = float(stats.pearsonr(xr, yr).statistic)
        perm_vals = []
        for _ in range(n_perm):
            yp = rng.permutation(yr)
            val = stats.pearsonr(xr, yp).statistic
            if np.isfinite(val):
                perm_vals.append(float(val))
        p_perm = (1 + sum(abs(v) >= abs(observed) for v in perm_vals)) / (len(perm_vals) + 1) if perm_vals else np.nan
        lo, hi = bootstrap_corr_ci(xr, yr, "pearson", rng, n_bootstrap)
        rows.append({"backbone": backbone, "target": target, "feature": feature, "n_valid": len(sub), "observed_statistic": observed, "p_perm": p_perm, "n_permutations": len(perm_vals), "bootstrap_ci_low": lo, "bootstrap_ci_high": hi})
    return pd.DataFrame(rows)


def write_plots(joined: pd.DataFrame, spearman: pd.DataFrame, partial: pd.DataFrame, fixed: pd.DataFrame, features: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. residual vs volume change by backbone.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, backbone in zip(axes.ravel(), BACKBONE_ORDER):
        sub = joined[(joined["backbone"] == backbone) & np.isfinite(joined["abs_relative_volume_change"]) & np.isfinite(joined["abs_r_formula"])]
        if len(sub):
            x = np.clip(sub["abs_relative_volume_change"].to_numpy(float), 0, np.nanpercentile(sub["abs_relative_volume_change"], 99))
            y = np.clip(sub["abs_r_formula"].to_numpy(float), 0, np.nanpercentile(sub["abs_r_formula"], 99))
            ax.hexbin(x, y, gridsize=40, mincnt=1, cmap="viridis")
            srow = spearman[(spearman["backbone"] == backbone) & (spearman["target"] == "abs_r_formula") & (spearman["feature"] == "abs_relative_volume_change")]
            prow = partial[(partial["backbone"] == backbone) & (partial["target"] == "abs_r_formula") & (partial["feature"] == "abs_relative_volume_change")]
            label = ""
            if len(srow):
                label += f"rho={srow.iloc[0]['spearman_rho']:.2f}"
            if len(prow):
                label += f", partial={prow.iloc[0]['partial_r']:.2f}"
            ax.text(0.02, 0.95, label, transform=ax.transAxes, va="top", fontsize=9)
        ax.set_title(backbone)
        ax.set_xlabel("|relative volume change|")
        ax.set_ylabel("|r_formula| (V)")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(fig_dir / f"residual_vs_volume_change_all_backbones.{ext}", dpi=300)
    plt.close(fig)

    # 2. heatmap of partial correlations for primary features.
    heat = partial[partial["feature"].isin(PRIMARY_FEATURES)].copy()
    heat["col"] = heat["backbone"] + " / " + heat["target"].str.replace("abs_", "|", regex=False)
    pivot = heat.pivot_table(index="feature", columns="col", values="partial_r", aggfunc="first")
    if not pivot.empty:
        fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(pivot.columns)), max(6, 0.28 * len(pivot.index))))
        im = ax.imshow(pivot.fillna(0.0).to_numpy(float), cmap="coolwarm", vmin=-0.5, vmax=0.5, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        fig.colorbar(im, ax=ax, label="partial Spearman approximation")
        ax.set_title("Feature-target partial correlations controlling working ion")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(fig_dir / f"feature_correlation_heatmap.{ext}", dpi=300)
        plt.close(fig)

    # 3. top feature effects by delta adjusted R2.
    top = fixed.dropna(subset=["delta_adjusted_r2_vs_ion_only"]).copy()
    top = top[top["backbone"].isin(BACKBONE_ORDER)].sort_values("delta_adjusted_r2_vs_ion_only", ascending=False).head(20)
    if len(top):
        labels = [f"{r.backbone}: {r.feature}\n{r.target}" for r in top.itertuples()]
        fig, ax = plt.subplots(figsize=(10, max(5, 0.35 * len(top))))
        ax.barh(range(len(top)), top["delta_adjusted_r2_vs_ion_only"].to_numpy(float))
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Delta adjusted R2 vs ion-only model")
        ax.set_title("Top feature effects")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(fig_dir / f"top_feature_effects.{ext}", dpi=300)
        plt.close(fig)

    # 4. coordination availability or relationship plot.
    coord_cols = ["ion_coord_ch_mean", "ion_coord_dis_mean", "ion_coord_abs_delta"]
    coverage = features[coord_cols].notna().mean().reset_index()
    coverage.columns = ["feature", "availability_fraction"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(coverage["feature"], coverage["availability_fraction"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("availability fraction")
    ax.set_title("Working-ion coordination feature availability")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(fig_dir / f"coordination_change_plot.{ext}", dpi=300)
    plt.close(fig)


def write_report(
    out_dir: Path,
    fig_dir: Path,
    feature_summary: dict[str, Any],
    target_audit: dict[str, Any],
    spearman: pd.DataFrame,
    partial: pd.DataFrame,
    fixed: pd.DataFrame,
    multivar: pd.DataFrame,
    perm: pd.DataFrame,
    features: pd.DataFrame,
) -> None:
    top_partial = partial.dropna(subset=["partial_r"]).sort_values("partial_r", key=lambda s: s.abs(), ascending=False).head(10)
    strong = partial.dropna(subset=["partial_r"])
    strong = strong[strong["partial_r"].abs() > 0.3].sort_values("partial_r", key=lambda s: s.abs(), ascending=False)
    coord_avail = features[["ion_coord_ch_mean", "ion_coord_dis_mean", "ion_coord_abs_delta"]].notna().mean().to_dict()
    max_abs = float(top_partial["partial_r"].abs().max()) if len(top_partial) else np.nan

    lines = [
        "# Residual Physical Attribution Report",
        "",
        "This analysis uses the 7620 aligned endpoint-pair universe from `data/eform/battery_endpoint_pairs_eform.jsonl`.",
        "It analyzes known endpoint pairs only; unrecorded candidates are not used as negatives.",
        "",
        "## Alignment",
        "",
        f"- Input pairs: {feature_summary['input_pairs']}",
        f"- Successfully featurized pairs: {feature_summary['successfully_featurized_pairs']}",
        f"- Dropped pairs: {feature_summary['dropped_pairs']}",
        f"- Target rows after feature alignment: {target_audit['target_rows_after_feature_alignment']}",
        f"- Backbone aligned counts: `{target_audit['backbone_success_counts']}`",
        "",
        "## Main Findings",
        "",
    ]
    if len(strong):
        lines.append(f"- Several feature-target associations exceed |partial Spearman| > 0.3 after controlling working ion. The strongest absolute partial association is {max_abs:.3f}.")
    else:
        lines.append(f"- No feature reaches |partial Spearman| > 0.3 after controlling working ion. The strongest absolute partial association is {max_abs:.3f}; macroscopic structural descriptors therefore explain only part of the residual behavior.")
    lines += [
        "- The strongest associations are listed below and should be interpreted as correlation, not causality.",
        "",
        top_partial[["backbone", "target", "feature", "n_valid", "partial_r", "q_value"]].to_markdown(index=False),
        "",
        "## Coordination Feature Coverage",
        "",
        f"- Charged endpoint coordination mean availability: {coord_avail.get('ion_coord_ch_mean', np.nan):.3f}",
        f"- Discharged endpoint coordination mean availability: {coord_avail.get('ion_coord_dis_mean', np.nan):.3f}",
        f"- Coordination-change availability: {coord_avail.get('ion_coord_abs_delta', np.nan):.3f}",
        "",
        "Charged endpoints often contain no working-ion sites, so coordination-change features have limited coverage. These are best treated as appendix diagnostics unless coverage is sufficient for a specific ion/system.",
        "",
        "## Recommended Placement",
        "",
    ]
    if len(strong):
        lines += [
            "- Main text: report the strongest robust partial correlations and the residual-vs-volume figure.",
            "- Appendix: full Spearman/partial/fixed-effect tables, permutation checks, and coordination coverage.",
        ]
    else:
        lines += [
            "- Main text or short discussion: state that simple macroscopic structural descriptors do not fully explain the residuals.",
            "- Appendix: full attribution tables and coordination coverage.",
        ]
    lines += [
        "",
        "## Limitations",
        "",
        "- Correlations are not causal mechanisms.",
        "- Bader charge, oxidation-state change, and migration bottleneck radius are not computed because reliable inputs are not present in this repository.",
        "- CHGNet uses the existing total-energy route from residual diagnostics; Crystalformer, ALIGNN, and M3GNet use formation-energy routes.",
        "- Sample-level pooled results and backbone-specific results are both provided; they should not be conflated with macro-over-fold model performance.",
        "",
        "## Figures",
        "",
        f"- `{fig_dir / 'residual_vs_volume_change_all_backbones.png'}`",
        f"- `{fig_dir / 'feature_correlation_heatmap.png'}`",
        f"- `{fig_dir / 'top_feature_effects.png'}`",
        f"- `{fig_dir / 'coordination_change_plot.png'}`",
        "",
        "## Typst-ready Draft",
        "",
    ]
    if len(strong):
        draft = [
            "== 6.8 残差与结构变化因子的关联",
            "",
            "为进一步解释公式电压残差的来源，我们在 7620 条对齐端点反应对上计算了晶胞体积变化、密度变化、组成复杂度、工作离子嵌入量以及局部配位等结构/化学描述符，并分别分析其与 $|r_\\mathrm{formula}|$ 及端点能量误差差分传播项的相关性。控制工作离子固定效应后，若干描述符仍显示非零关联（见 @fig:residual-physical-attribution 和 @tbl:residual-attribution-top）。这些结果表明，宏观结构变化与残差大小存在统计关联，但该分析不构成因果证明；剩余误差仍可能来自局部配位、电荷重排和 backbone 能量头的系统误差。",
        ]
    else:
        draft = [
            "== 残差物理归因的附录分析",
            "",
            "我们进一步检查了晶胞体积变化、密度变化、组成复杂度、工作离子嵌入量和局部配位等宏观结构/化学描述符是否能够解释公式电压残差。控制工作离子固定效应后，没有单一描述符达到强相关阈值 $|r|>0.3$。这说明这些可直接从端点结构获得的宏观特征只能解释部分残差；剩余误差可能来自更局域的配位变化、电荷重排、氧化态变化、迁移通道几何或不同 backbone 能量头的系统偏差。",
        ]
    lines += draft
    lines += [
        "",
        "### Appendix table snippet",
        "",
        "```typst",
        "#table(",
        "  columns: 7,",
        "  [Feature], [Target], [Backbone], [n], [Spearman], [Partial Spearman], [q-value],",
    ]
    top_join = top_partial.merge(
        spearman[["backbone", "target", "feature", "spearman_rho"]],
        on=["backbone", "target", "feature"],
        how="left",
    ).merge(
        fixed[["backbone", "target", "feature", "delta_adjusted_r2_vs_ion_only"]],
        on=["backbone", "target", "feature"],
        how="left",
    )
    for r in top_join.head(10).itertuples(index=False):
        lines.append(f"  [{r.feature}], [{r.target}], [{r.backbone}], [{int(r.n_valid)}], [{r.spearman_rho:.3f}], [{r.partial_r:.3f}], [{r.q_value:.3g}],")
    lines += [" )", "```", ""]
    (out_dir / "residual_physical_attribution_report.md").write_text("\n".join(lines), encoding="utf-8")

    notes = [
        "# Residual Physical Attribution Notes",
        "",
        "## Structure parser",
        "",
        "Endpoint structures are loaded from `data/eform/endpoint_structures.jsonl` with `pymatgen.core.Structure.from_dict`.",
        "",
        "## Coordination method",
        "",
        "Working-ion coordination is computed with `pymatgen.analysis.local_env.MinimumDistanceNN(cutoff=4.0)`. If an endpoint contains no working-ion sites, coordination columns are NaN and the reason is recorded.",
        "",
        "## Ionic radius table",
        "",
        "The script uses a small explicit ionic-radius table for the project working ions, using common Shannon-like radii in Angstrom for typical oxidation states/coordination. These values are descriptors, not fitted parameters.",
        "",
        pd.DataFrame([{"ion": k, "radius_angstrom": v, "category": ION_CATEGORY.get(k)} for k, v in ION_RADII_ANGSTROM.items()]).to_markdown(index=False),
        "",
        "## Missing data policy",
        "",
        "Feature failures are recorded in `feature_alignment_audit.csv`. Pair rows are not silently dropped. Feature-level unavailable values are kept as NaN.",
        "",
        "## Target construction policy",
        "",
        "`abs_r_formula` and `abs_scaled_endpoint_energy_error_difference` are read from `analysis/residual_diagnostics/energy_error_propagation_pairs.parquet`, preserving the existing residual diagnostics energy reference policy.",
        "",
        "## Optional unavailable features",
        "",
        "Bader charge difference, oxidation-state change, and ion migration bottleneck radius are future optional features. They are not computed here because reliable inputs or mature project tools are not present.",
        "",
    ]
    (out_dir / "residual_physical_attribution_notes.md").write_text("\n".join(notes), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Residual physical attribution analysis for PBERA endpoint pairs.")
    parser.add_argument("--pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--structures", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--residual-predictions", type=Path, default=Path("analysis/residual_diagnostics/residual_predictions_aligned.parquet"))
    parser.add_argument("--energy-error-pairs", type=Path, default=Path("analysis/residual_diagnostics/energy_error_propagation_pairs.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/residual_physical_attribution"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures/residual_physical_attribution"))
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-coordination", action="store_true")
    args = parser.parse_args()

    paths = Paths(
        pairs=args.pairs,
        structures=args.structures,
        residual_predictions=args.residual_predictions,
        energy_error_pairs=args.energy_error_pairs,
        output_dir=args.output_dir,
        fig_dir=args.fig_dir,
    )
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    paths.fig_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    features, feature_audit, feature_summary = compute_pair_features(paths, coordination=not args.no_coordination)
    targets, target_audit = align_targets(paths, features)
    joined = targets.merge(features, on=["pair_id", "working_ion"], how="left", suffixes=("", "_feature"))
    feature_cols = numeric_feature_columns(features)

    # Add repeated total/audit columns required by downstream checks.
    for backbone, count in target_audit["backbone_success_counts"].items():
        feature_audit[f"aligned_count_{backbone}"] = count
    feature_audit["keeps_7620_pair_universe"] = target_audit["keeps_7620_pair_universe"]

    spearman = spearman_table(joined, feature_cols, rng, args.bootstrap_resamples)
    partial = partial_table(joined, feature_cols, rng, args.bootstrap_resamples)
    fixed, multivar = fixed_effect_tables(joined, feature_cols)
    perm = permutation_top(partial, joined, rng, args.permutations, args.bootstrap_resamples)

    features.to_parquet(paths.output_dir / "endpoint_pair_physical_features.parquet", index=False)
    feature_audit.to_csv(paths.output_dir / "feature_alignment_audit.csv", index=False)
    targets.to_parquet(paths.output_dir / "attribution_targets_aligned.parquet", index=False)
    spearman.to_csv(paths.output_dir / "spearman_correlations.csv", index=False)
    partial.to_csv(paths.output_dir / "partial_correlations_working_ion_fixed_effect.csv", index=False)
    fixed.to_csv(paths.output_dir / "fixed_effect_regression_summary.csv", index=False)
    multivar.to_csv(paths.output_dir / "multivariate_regression_summary.csv", index=False)
    perm.to_csv(paths.output_dir / "permutation_or_bootstrap_summary.csv", index=False)
    (paths.output_dir / "alignment_summary.json").write_text(
        json.dumps({"feature_summary": feature_summary, "target_audit": target_audit}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (paths.output_dir / "config_used.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    (paths.output_dir / "environment.json").write_text(
        json.dumps({"python": sys.version, "platform": platform.platform(), "pandas": pd.__version__}, indent=2),
        encoding="utf-8",
    )

    write_plots(joined, spearman, partial, fixed, features, paths.fig_dir)
    write_report(paths.output_dir, paths.fig_dir, feature_summary, target_audit, spearman, partial, fixed, multivar, perm, features)

    top10 = partial.dropna(subset=["partial_r"]).sort_values("partial_r", key=lambda s: s.abs(), ascending=False).head(10)
    strong = top10[top10["partial_r"].abs() > 0.3]
    print(json.dumps({
        "features_computed": len(feature_cols),
        "pairs_featurized": int(len(features)),
        "target_rows": int(len(targets)),
        "top10_abs_partial_spearman": top10[["backbone", "target", "feature", "n_valid", "partial_r"]].to_dict(orient="records"),
        "features_with_abs_partial_gt_0p3": strong[["backbone", "target", "feature", "partial_r"]].to_dict(orient="records"),
        "output_dir": str(paths.output_dir),
        "fig_dir": str(paths.fig_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

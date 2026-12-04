from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from battery_crystalformer.evaluation.native_energy_reconstruct import reconstruct_row
from battery_crystalformer.ion_features import working_ion_features
from battery_crystalformer.screening.io import (
    load_config,
    load_embedding_map,
    load_energy_cache,
    load_folds,
    load_jsonl,
    scaler_from_dict,
    write_json,
)
from battery_crystalformer.screening.models import load_pair_model


class PairDecisionDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], embeddings: dict[str, np.ndarray]) -> None:
        self.rows = rows
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        return {
            "charged": torch.tensor(self.embeddings[str(row["charge_endpoint_id"])], dtype=torch.float32),
            "discharged": torch.tensor(self.embeddings[str(row["discharge_endpoint_id"])], dtype=torch.float32),
            "ion_features": torch.tensor(working_ion_features(row.get("working_ion")), dtype=torch.float32),
        }


def _coerce_paths(args: argparse.Namespace) -> argparse.Namespace:
    for name in ["pairs", "embeddings", "energy_cache", "folds_json", "direct_run_dir", "pbera_run_dir", "out_dir"]:
        value = getattr(args, name, None)
        if value is not None and not isinstance(value, Path):
            setattr(args, name, Path(value))
    return args


def _parse_float_csv(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_window_csv(value: str) -> list[tuple[float, float]]:
    windows = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        low, high = item.split(":", 1)
        windows.append((float(low), float(high)))
    return windows


def _fold_checkpoint(run_dir: Path | None, split_name: str, fold: int) -> Path | None:
    if run_dir is None:
        return None
    path = run_dir / f"{split_name}_fold{fold}" / "best.pt"
    return path if path.exists() else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _progress(iterable, *, enabled: bool, **kwargs):
    if enabled and tqdm is not None:
        return tqdm(iterable, **kwargs)
    return iterable


def _predict_voltage(
    checkpoint: Path | None,
    rows: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    emb_dim: int,
    device: str,
    batch_size: int,
    amp: bool,
    scaler_key: str,
    progress_enabled: bool,
    desc: str,
) -> np.ndarray:
    if checkpoint is None:
        return np.full(len(rows), np.nan, dtype=float)
    model, scaler = load_pair_model(checkpoint, emb_dim, device, scaler_key=scaler_key)
    loader = DataLoader(PairDecisionDataset(rows, embeddings), batch_size=batch_size, shuffle=False)
    pred_scaled = []
    with torch.no_grad():
        for batch in _progress(loader, enabled=progress_enabled, desc=desc, unit="batch", leave=False):
            charged = batch["charged"].to(device)
            discharged = batch["discharged"].to(device)
            ion_features = batch["ion_features"].to(device)
            with torch.autocast(device_type="cuda", enabled=amp and str(device).startswith("cuda")):
                pred = model(charged, discharged, ion_features=ion_features)
            pred_scaled.append(pred.detach().cpu().numpy())
    return scaler.inverse_values(np.concatenate(pred_scaled))


def _formula_predictions(
    rows: list[dict[str, Any]],
    endpoint_energy: dict[str, float],
    energy_kind: str,
    ion_reference_source: str,
) -> np.ndarray:
    values = []
    for row in rows:
        try:
            values.append(float(reconstruct_row(row, endpoint_energy, energy_kind, ion_reference_source)["average_voltage_pred"]))
        except Exception:
            values.append(float("nan"))
    return np.asarray(values, dtype=float)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return {"mae": math.nan, "rmse": math.nan, "bias": math.nan, "overestimation_rate": math.nan, "mean_overestimation": math.nan}
    err = y_pred[mask] - y_true[mask]
    over = err > 0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "overestimation_rate": float(np.mean(over)),
        "mean_overestimation": float(np.mean(err[over])) if np.any(over) else 0.0,
    }


def _binary_metrics(y_true_label: np.ndarray, y_pred_label: np.ndarray) -> dict[str, float | int]:
    tp = int(np.sum((y_true_label == 1) & (y_pred_label == 1)))
    fp = int(np.sum((y_true_label == 0) & (y_pred_label == 1)))
    tn = int(np.sum((y_true_label == 0) & (y_pred_label == 0)))
    fn = int(np.sum((y_true_label == 1) & (y_pred_label == 0)))
    precision = tp / (tp + fp) if tp + fp > 0 else math.nan
    recall = tp / (tp + fn) if tp + fn > 0 else math.nan
    specificity = tn / (tn + fp) if tn + fp > 0 else math.nan
    f1 = 2.0 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else math.nan
    fpr = fp / (fp + tn) if fp + tn > 0 else math.nan
    fdr = fp / (tp + fp) if tp + fp > 0 else math.nan
    return {
        "n": int(len(y_true_label)),
        "n_total": int(len(y_true_label)),
        "positive_count": int(np.sum(y_true_label == 1)),
        "n_positive": int(np.sum(y_true_label == 1)),
        "positive_rate": float(np.mean(y_true_label == 1)) if len(y_true_label) else math.nan,
        "predicted_positive_count": int(np.sum(y_pred_label == 1)),
        "n_pred_positive": int(np.sum(y_pred_label == 1)),
        "pred_positive_rate": float(np.mean(y_pred_label == 1)) if len(y_pred_label) else math.nan,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2.0) if np.isfinite(recall) and np.isfinite(specificity) else math.nan,
        "false_positive_rate": float(fpr),
        "false_discovery_rate": float(fdr),
        "false_high_voltage_rate": float(fdr),
    }


def _common_finite_rows(rows: list[dict[str, Any]], methods: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pred_keys = ["v_formula"]
    if "direct" in methods:
        pred_keys.append("v_direct")
    if "pbera" in methods:
        pred_keys.append("v_hybrid")
    kept = []
    drop_counts = {"nonfinite_v_true": 0, **{f"nonfinite_{key}": 0 for key in pred_keys}}
    for row in rows:
        ok = np.isfinite(float(row["v_true"]))
        if not ok:
            drop_counts["nonfinite_v_true"] += 1
        for key in pred_keys:
            finite = np.isfinite(float(row[key]))
            if not finite:
                drop_counts[f"nonfinite_{key}"] += 1
            ok = ok and finite
        if ok:
            kept.append(row)
    return kept, {"input_rows": len(rows), "kept_common_rows": len(kept), **drop_counts}


def _decision_rows_for_fold(
    prediction_rows: list[dict[str, Any]],
    split_name: str,
    fold: int,
    heldout_ion: str | None,
    thresholds: list[float],
    windows: list[tuple[float, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    high_rows = []
    window_rows = []
    bias_rows = []
    y_true = np.asarray([float(row["v_true"]) for row in prediction_rows], dtype=float)
    for method, pred_key in [("formula", "v_formula"), ("direct", "v_direct"), ("pbera", "v_hybrid")]:
        y_pred = np.asarray([float(row[pred_key]) for row in prediction_rows], dtype=float)
        finite = np.isfinite(y_true) & np.isfinite(y_pred)
        yt = y_true[finite]
        yp = y_pred[finite]
        reg = _regression_metrics(yt, yp)
        for threshold in thresholds:
            metrics = _binary_metrics((yt >= threshold).astype(int), (yp >= threshold).astype(int))
            high_rows.append(
                {
                    "split_name": split_name,
                    "fold": fold,
                    "heldout_ion": heldout_ion,
                    "method": method,
                    "threshold": threshold,
                    **reg,
                    **metrics,
                    "high_voltage_false_positive_count": metrics["fp"],
                    "high_voltage_false_negative_count": metrics["fn"],
                }
            )
        for low, high in windows:
            metrics = _binary_metrics(((yt >= low) & (yt <= high)).astype(int), ((yp >= low) & (yp <= high)).astype(int))
            window_rows.append(
                {
                    "split_name": split_name,
                    "fold": fold,
                    "heldout_ion": heldout_ion,
                    "method": method,
                    "window_low": low,
                    "window_high": high,
                    **reg,
                    **metrics,
                }
            )
        high4 = _binary_metrics((yt >= 4.0).astype(int), (yp >= 4.0).astype(int))
        bias_rows.append(
            {
                "split_name": split_name,
                "fold": fold,
                "heldout_ion": heldout_ion,
                "method": method,
                **reg,
                "high_voltage_threshold": 4.0,
                "high_voltage_false_positive_count": high4["fp"],
                "high_voltage_false_negative_count": high4["fn"],
            }
        )
    return high_rows, window_rows, bias_rows


def _summary(rows: list[dict[str, Any]], group_keys: list[str], metric_keys: list[str]) -> list[dict[str, Any]]:
    groups = sorted({tuple(row.get(key) for key in group_keys) for row in rows})
    out = []
    for group in groups:
        group_rows = [row for row in rows if tuple(row.get(key) for key in group_keys) == group]
        summary = {key: value for key, value in zip(group_keys, group, strict=True)}
        summary["folds"] = len(group_rows)
        for metric in metric_keys:
            vals = np.asarray([float(row[metric]) for row in group_rows if row.get(metric) is not None], dtype=float)
            vals = vals[np.isfinite(vals)]
            summary[f"{metric}_mean"] = float(np.mean(vals)) if vals.size else math.nan
            summary[f"{metric}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0 if vals.size == 1 else math.nan
            if metric.startswith("n_") or metric in {"positive_count", "predicted_positive_count", "tp", "fp", "tn", "fn"}:
                summary[f"{metric}_sum"] = int(np.sum(vals)) if vals.size else 0
        out.append(summary)
    return out


def _metric_from_arrays(y_true: np.ndarray, y_pred: np.ndarray, metric: str, decision: tuple[str, float, float | None] | None) -> float:
    if metric in {"mae", "rmse", "bias", "overestimation_rate", "mean_overestimation"}:
        return float(_regression_metrics(y_true, y_pred)[metric])
    if decision is None:
        return math.nan
    kind, low, high = decision
    if kind == "threshold":
        true_label = (y_true >= low).astype(int)
        pred_label = (y_pred >= low).astype(int)
    else:
        assert high is not None
        true_label = ((y_true >= low) & (y_true <= high)).astype(int)
        pred_label = ((y_pred >= low) & (y_pred <= high)).astype(int)
    return float(_binary_metrics(true_label, pred_label)[metric])


def _paired_bootstrap_rows(
    prediction_rows: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
    baselines: list[str],
    metrics: list[str],
    n_resamples: int,
    confidence: float,
    seed: int,
) -> list[dict[str, Any]]:
    method_keys = {"formula": "v_formula", "direct": "v_direct", "pbera": "v_hybrid"}
    out = []
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    for condition in conditions:
        split_name = str(condition["split_name"])
        subset = [row for row in prediction_rows if row["split_name"] == split_name]
        if not subset:
            continue
        y_true_all = np.asarray([float(row["v_true"]) for row in subset], dtype=float)
        pbera_all = np.asarray([float(row["v_hybrid"]) for row in subset], dtype=float)
        if condition["kind"] == "threshold":
            decision = ("threshold", float(condition["threshold"]), None)
            condition_fields = {"split_name": split_name, "threshold": float(condition["threshold"])}
        else:
            decision = ("window", float(condition["window_low"]), float(condition["window_high"]))
            condition_fields = {"split_name": split_name, "window_low": float(condition["window_low"]), "window_high": float(condition["window_high"])}
        for baseline in baselines:
            base_key = method_keys[baseline]
            base_all = np.asarray([float(row[base_key]) for row in subset], dtype=float)
            finite = np.isfinite(y_true_all) & np.isfinite(pbera_all) & np.isfinite(base_all)
            y_true = y_true_all[finite]
            pbera_pred = pbera_all[finite]
            base_pred = base_all[finite]
            n = int(y_true.shape[0])
            if n == 0:
                continue
            for metric in metrics:
                pbera_value = _metric_from_arrays(y_true, pbera_pred, metric, decision)
                baseline_value = _metric_from_arrays(y_true, base_pred, metric, decision)
                observed_diff = pbera_value - baseline_value
                diffs = []
                if n_resamples > 0:
                    for _ in range(n_resamples):
                        idx = rng.integers(0, n, size=n)
                        diffs.append(
                            _metric_from_arrays(y_true[idx], pbera_pred[idx], metric, decision)
                            - _metric_from_arrays(y_true[idx], base_pred[idx], metric, decision)
                        )
                arr = np.asarray(diffs, dtype=float)
                arr = arr[np.isfinite(arr)]
                row = {
                    **condition_fields,
                    "comparison": f"pbera_vs_{baseline}",
                    "metric": metric,
                    "n_samples": n,
                    "pbera_value": pbera_value,
                    "baseline_value": baseline_value,
                    "effect_size_pbera_minus_baseline": observed_diff,
                    "bootstrap_n_resamples": int(n_resamples),
                    "bootstrap_confidence": float(confidence),
                    "bootstrap_ci_low": float(np.quantile(arr, alpha)) if arr.size else math.nan,
                    "bootstrap_ci_high": float(np.quantile(arr, 1.0 - alpha)) if arr.size else math.nan,
                }
                out.append(row)
    return out


def _paired_comparisons(
    rows: list[dict[str, Any]],
    group_keys: list[str],
    metric_keys: list[str],
    baselines: list[str],
) -> list[dict[str, Any]]:
    out = []
    condition_keys = [key for key in group_keys if key != "method"]
    conditions = sorted({tuple(row.get(key) for key in condition_keys) for row in rows})
    for condition in conditions:
        condition_rows = [row for row in rows if tuple(row.get(key) for key in condition_keys) == condition]
        folds = sorted({row["fold"] for row in condition_rows})
        for baseline in baselines:
            for metric in metric_keys:
                pbera_vals = []
                base_vals = []
                for fold in folds:
                    pbera_row = next((row for row in condition_rows if row["fold"] == fold and row["method"] == "pbera"), None)
                    base_row = next((row for row in condition_rows if row["fold"] == fold and row["method"] == baseline), None)
                    if pbera_row is None or base_row is None:
                        continue
                    pv = float(pbera_row.get(metric, math.nan))
                    bv = float(base_row.get(metric, math.nan))
                    if np.isfinite(pv) and np.isfinite(bv):
                        pbera_vals.append(pv)
                        base_vals.append(bv)
                if not pbera_vals:
                    continue
                diff = np.asarray(pbera_vals) - np.asarray(base_vals)
                p_value = math.nan
                if wilcoxon is not None and len(diff) > 1 and np.any(np.abs(diff) > 1e-12):
                    try:
                        p_value = float(wilcoxon(diff).pvalue)
                    except Exception:
                        p_value = math.nan
                row = {key: value for key, value in zip(condition_keys, condition, strict=True)}
                row.update(
                    {
                        "comparison": f"pbera_vs_{baseline}",
                        "metric": metric,
                        "folds": len(diff),
                        "pbera_mean": float(np.mean(pbera_vals)),
                        "baseline_mean": float(np.mean(base_vals)),
                        "mean_difference_pbera_minus_baseline": float(np.mean(diff)),
                        "effect_size_pbera_minus_baseline": float(np.mean(diff)),
                        "wilcoxon_p_value": p_value,
                    }
                )
                out.append(row)
    return out


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    config = load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Voltage-decision screening under strict splits.", parents=[pre_parser])
    parser.add_argument("--pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/crystalformer/endpoint_embeddings.npz"))
    parser.add_argument("--energy-cache", type=Path, required=False)
    parser.add_argument("--folds-json", type=Path, required=False)
    parser.add_argument("--direct-run-dir", type=Path, default=None)
    parser.add_argument("--pbera-run-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/screening/voltage_decision_screening"))
    parser.add_argument("--split-name", type=str, default="endpoint_disjoint")
    parser.add_argument("--methods", type=str, default="formula,direct,pbera")
    parser.add_argument("--thresholds", type=str, default="3.0,3.5,4.0,4.5")
    parser.add_argument("--windows", type=str, default="2.0:4.5,2.5:4.5,3.0:4.5,3.0:5.0")
    parser.add_argument("--energy-kind", choices=["formation_energy_per_atom", "total_energy_per_atom", "total_energy_per_structure"], default="formation_energy_per_atom")
    parser.add_argument("--ion-reference-source", type=str, default="mp_entry")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--bootstrap-n-resamples", type=int, default=1000)
    parser.add_argument("--bootstrap-confidence", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    parser.set_defaults(**{key: value for key, value in config.items() if key != "bootstrap"})
    args = _coerce_paths(parser.parse_args(remaining))
    args.config = pre_args.config
    return args


def main() -> None:
    args = parse_args()
    if args.energy_cache is None:
        raise SystemExit("--energy-cache is required unless provided by --config")
    if args.folds_json is None:
        if args.pbera_run_dir is not None:
            args.folds_json = args.pbera_run_dir / "splits" / f"{args.split_name}_folds.json"
        elif args.direct_run_dir is not None:
            args.folds_json = args.direct_run_dir / "splits" / f"{args.split_name}_folds.json"
        else:
            raise SystemExit("--folds-json is required when no run dir is provided")

    rows = load_jsonl(args.pairs)
    embeddings = load_embedding_map(args.embeddings)
    endpoint_energy = load_energy_cache(args.energy_cache)
    folds = load_folds(args.folds_json)
    if args.max_folds is not None:
        folds = folds[: args.max_folds]
    emb_dim = int(next(iter(embeddings.values())).shape[0])
    thresholds = _parse_float_csv(args.thresholds)
    windows = _parse_window_csv(args.windows)
    methods = {item.strip() for item in str(args.methods).split(",") if item.strip()}
    amp = (not args.no_amp) and str(args.device).startswith("cuda")
    progress_enabled = (not args.no_progress) and tqdm is not None

    print(
        json.dumps(
            {
                "stage": "loaded_voltage_decision_inputs",
                "pairs": len(rows),
                "embeddings": len(embeddings),
                "energy_entries": len(endpoint_energy),
                "folds": len(folds),
                "task": "Voltage-decision screening under strict splits",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    prediction_rows: list[dict[str, Any]] = []
    high_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    bias_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []

    for fold in _progress(folds, enabled=progress_enabled, desc="decision folds", unit="fold"):
        indexed_val_rows = [
            (idx, rows[idx])
            for idx in fold.val_indices
            if str(rows[idx].get("charge_endpoint_id")) in embeddings and str(rows[idx].get("discharge_endpoint_id")) in embeddings
        ]
        val_rows = [row for _, row in indexed_val_rows]
        direct_checkpoint = _fold_checkpoint(args.direct_run_dir, args.split_name, fold.fold)
        pbera_checkpoint = _fold_checkpoint(args.pbera_run_dir, args.split_name, fold.fold)
        if "direct" in methods and direct_checkpoint is None:
            raise FileNotFoundError(f"Missing direct checkpoint for split={args.split_name} fold={fold.fold}")
        if "pbera" in methods and pbera_checkpoint is None:
            raise FileNotFoundError(f"Missing PBERA checkpoint for split={args.split_name} fold={fold.fold}")
        checkpoint_rows.append(
            {
                "split_name": args.split_name,
                "fold": fold.fold,
                "heldout_ion": fold.heldout_ion,
                "direct_checkpoint": str(direct_checkpoint) if direct_checkpoint is not None else None,
                "pbera_checkpoint": str(pbera_checkpoint) if pbera_checkpoint is not None else None,
                "direct_checkpoint_exists": direct_checkpoint is not None,
                "pbera_checkpoint_exists": pbera_checkpoint is not None,
                "val_rows": len(val_rows),
            }
        )
        formula_pred = _formula_predictions(val_rows, endpoint_energy, args.energy_kind, args.ion_reference_source)
        direct_pred = (
            _predict_voltage(
                direct_checkpoint,
                val_rows,
                embeddings,
                emb_dim,
                args.device,
                args.batch_size,
                amp,
                "target_scaler",
                progress_enabled,
                f"fold {fold.fold} direct",
            )
            if "direct" in methods
            else np.full(len(val_rows), np.nan)
        )
        residual_pred = (
            _predict_voltage(
                pbera_checkpoint,
                val_rows,
                embeddings,
                emb_dim,
                args.device,
                args.batch_size,
                amp,
                "residual_scaler",
                progress_enabled,
                f"fold {fold.fold} pbera",
            )
            if "pbera" in methods
            else np.full(len(val_rows), np.nan)
        )
        hybrid_pred = formula_pred + residual_pred

        fold_prediction_rows = []
        for local_idx, row in enumerate(val_rows):
            out = {
                "split_name": args.split_name,
                "fold": fold.fold,
                "heldout_ion": fold.heldout_ion,
                "source_index": int(indexed_val_rows[local_idx][0]),
                "pair_id": row.get("pair_id"),
                "battery_id": row.get("battery_id"),
                "working_ion": row.get("working_ion"),
                "charge_endpoint_id": row.get("charge_endpoint_id"),
                "discharge_endpoint_id": row.get("discharge_endpoint_id"),
                "formula_charge": row.get("formula_charge"),
                "formula_discharge": row.get("formula_discharge"),
                "v_true": float(row["average_voltage"]),
                "v_formula": float(formula_pred[local_idx]),
                "v_direct": float(direct_pred[local_idx]),
                "delta_v_theta": float(residual_pred[local_idx]),
                "v_hybrid": float(hybrid_pred[local_idx]),
            }
            fold_prediction_rows.append(out)
        fold_prediction_rows, alignment = _common_finite_rows(fold_prediction_rows, methods)
        prediction_rows.extend(fold_prediction_rows)
        alignment_rows.append(
            {
                "split_name": args.split_name,
                "fold": fold.fold,
                "heldout_ion": fold.heldout_ion,
                **alignment,
            }
        )
        h_rows, w_rows, b_rows = _decision_rows_for_fold(fold_prediction_rows, args.split_name, fold.fold, fold.heldout_ion, thresholds, windows)
        high_rows.extend(h_rows)
        window_rows.extend(w_rows)
        bias_rows.extend(b_rows)
        print(
            json.dumps(
                {
                    "stage": "decision_fold_done",
                    "split_name": args.split_name,
                    "fold": fold.fold,
                    "heldout_ion": fold.heldout_ion,
                    "rows": len(fold_prediction_rows),
                    "input_rows": alignment["input_rows"],
                    "kept_common_rows": alignment["kept_common_rows"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    metric_keys = [
        "mae",
        "rmse",
        "bias",
        "overestimation_rate",
        "mean_overestimation",
        "n_total",
        "n_positive",
        "positive_rate",
        "n_pred_positive",
        "pred_positive_rate",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "false_positive_rate",
        "false_discovery_rate",
        "false_high_voltage_rate",
    ]
    bias_metric_keys = [
        "mae",
        "rmse",
        "bias",
        "overestimation_rate",
        "mean_overestimation",
        "high_voltage_false_positive_count",
        "high_voltage_false_negative_count",
    ]
    high_summary = _summary(high_rows, ["split_name", "threshold", "method"], metric_keys)
    window_summary = _summary(window_rows, ["split_name", "window_low", "window_high", "method"], metric_keys)
    bias_summary = _summary(bias_rows, ["split_name", "method"], bias_metric_keys)
    high_comparisons = _paired_comparisons(
        high_rows,
        ["split_name", "threshold", "method"],
        ["f1", "false_high_voltage_rate", "false_discovery_rate", "bias", "mae"],
        ["formula", "direct"],
    )
    window_comparisons = _paired_comparisons(
        window_rows,
        ["split_name", "window_low", "window_high", "method"],
        ["f1", "false_discovery_rate", "balanced_accuracy", "bias", "mae"],
        ["formula", "direct"],
    )
    high_conditions = [{"kind": "threshold", "split_name": args.split_name, "threshold": threshold} for threshold in thresholds]
    window_conditions = [
        {"kind": "window", "split_name": args.split_name, "window_low": low, "window_high": high}
        for low, high in windows
    ]
    high_bootstrap = _paired_bootstrap_rows(
        prediction_rows,
        high_conditions,
        ["formula", "direct"],
        ["f1", "false_high_voltage_rate", "false_discovery_rate", "balanced_accuracy", "bias", "mae"],
        args.bootstrap_n_resamples,
        args.bootstrap_confidence,
        args.bootstrap_seed,
    )
    window_bootstrap = _paired_bootstrap_rows(
        prediction_rows,
        window_conditions,
        ["formula", "direct"],
        ["f1", "false_discovery_rate", "balanced_accuracy", "bias", "mae"],
        args.bootstrap_n_resamples,
        args.bootstrap_confidence,
        args.bootstrap_seed + 17,
    )

    table_screening_1 = [
        row for row in high_summary if abs(float(row["threshold"]) - 4.0) < 1e-12 and row["method"] in {"formula", "direct", "pbera"}
    ]
    table_screening_2 = [
        row
        for row in window_summary
        if abs(float(row["window_low"]) - 3.0) < 1e-12 and abs(float(row["window_high"]) - 4.5) < 1e-12 and row["method"] in {"formula", "direct", "pbera"}
    ]

    metadata = {
        "task": "Voltage-decision screening under strict splits",
        "interpretation": [
            "This experiment evaluates reliable voltage decisions on held-out known endpoint pairs.",
            "It does not construct discharged-endpoint decoy pools.",
            "It does not treat unrecorded candidates as negatives.",
            "It does not rank candidates by predicted voltage as the primary screening metric.",
            "False high-voltage rate is P(V_true < T | V_pred >= T), equivalent to false discovery rate for high-voltage threshold decisions.",
            "Formula, direct, and PBERA are compared on the same fold/pair rows after common finite prediction alignment.",
            "Wilcoxon over folds is supplementary because fold counts are small; paired bootstrap over samples is also exported.",
        ],
        "checkpoints": checkpoint_rows,
        "alignment": alignment_rows,
        "thresholds": thresholds,
        "windows": windows,
    }
    args_payload = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}

    write_json(args.out_dir / "voltage_predictions.json", prediction_rows)
    write_json(args.out_dir / "high_voltage_decision_per_fold.json", high_rows)
    write_json(args.out_dir / "high_voltage_decision_summary.json", high_summary)
    write_json(args.out_dir / "target_window_decision_per_fold.json", window_rows)
    write_json(args.out_dir / "target_window_decision_summary.json", window_summary)
    write_json(args.out_dir / "bias_miscreen_per_fold.json", bias_rows)
    write_json(args.out_dir / "bias_miscreen_summary.json", bias_summary)
    write_json(args.out_dir / "paired_comparison.json", {"high_voltage": high_comparisons, "target_window": window_comparisons})
    write_json(args.out_dir / "paired_bootstrap.json", {"high_voltage": high_bootstrap, "target_window": window_bootstrap})
    write_json(args.out_dir / "alignment_audit.json", alignment_rows)
    write_json(args.out_dir / "table_screening_1_high_voltage_4p0.json", table_screening_1)
    write_json(args.out_dir / "table_screening_2_window_3p0_4p5.json", table_screening_2)
    write_json(args.out_dir / "metadata.json", {"args": args_payload, "metadata": metadata})
    _write_csv(args.out_dir / "voltage_predictions.csv", prediction_rows)
    _write_csv(args.out_dir / "high_voltage_decision_per_fold.csv", high_rows)
    _write_csv(args.out_dir / "high_voltage_decision_summary.csv", high_summary)
    _write_csv(args.out_dir / "target_window_decision_per_fold.csv", window_rows)
    _write_csv(args.out_dir / "target_window_decision_summary.csv", window_summary)
    _write_csv(args.out_dir / "bias_miscreen_per_fold.csv", bias_rows)
    _write_csv(args.out_dir / "bias_miscreen_summary.csv", bias_summary)
    _write_csv(args.out_dir / "paired_comparison_high_voltage.csv", high_comparisons)
    _write_csv(args.out_dir / "paired_comparison_target_window.csv", window_comparisons)
    _write_csv(args.out_dir / "paired_bootstrap_high_voltage.csv", high_bootstrap)
    _write_csv(args.out_dir / "paired_bootstrap_target_window.csv", window_bootstrap)
    _write_csv(args.out_dir / "alignment_audit.csv", alignment_rows)
    _write_csv(args.out_dir / "table_screening_1_high_voltage_4p0.csv", table_screening_1)
    _write_csv(args.out_dir / "table_screening_2_window_3p0_4p5.csv", table_screening_2)

    print(json.dumps({"high_voltage_summary": high_summary, "target_window_summary": window_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

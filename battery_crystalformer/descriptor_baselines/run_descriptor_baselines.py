from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn import preprocessing
from sklearn.decomposition import PCA

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from battery_crystalformer.descriptor_baselines.features import (
    TARGET_DERIVED_LEAKAGE_FIELDS,
    WORKING_IONS,
    build_feature_table,
    expected_feature_audit,
    feature_audit_rows,
    load_energy_cache_optional,
)
from battery_crystalformer.descriptor_baselines.models import build_model
from battery_crystalformer.metrics import regression_metrics
from battery_crystalformer.screening.io import SplitFold, load_config, load_folds, load_jsonl, write_json
from battery_crystalformer.targets import TargetScaler


@dataclass(frozen=True)
class IndexFold:
    split_name: str
    fold: int
    train: np.ndarray
    val: np.ndarray
    heldout_ion: str | None = None


class DescriptorDataset(Dataset):
    def __init__(self, x: np.ndarray, y_scaled: np.ndarray, y_raw: np.ndarray) -> None:
        self.x = x.astype(np.float32)
        self.y_scaled = y_scaled.astype(np.float32)
        self.y_raw = y_raw.astype(np.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.tensor(self.x[idx], dtype=torch.float32),
            "y": torch.tensor(self.y_scaled[idx], dtype=torch.float32),
            "y_raw": torch.tensor(self.y_raw[idx], dtype=torch.float32),
        }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_csv_with_fields(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = list(dict.fromkeys(fieldnames + sorted({key for row in rows for key in row})))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=merged)
        writer.writeheader()
        writer.writerows(rows)


def _progress(iterable, *, enabled: bool, **kwargs):
    if enabled and tqdm is not None:
        return tqdm(iterable, **kwargs)
    return iterable


def _status(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def _index_folds(feature_source_indices: list[int], split_name: str, folds: list[SplitFold]) -> list[IndexFold]:
    source_to_feature = {source_idx: pos for pos, source_idx in enumerate(feature_source_indices)}
    out = []
    for fold in folds:
        train = np.asarray([source_to_feature[idx] for idx in fold.train_indices if idx in source_to_feature], dtype=np.int64)
        val = np.asarray([source_to_feature[idx] for idx in fold.val_indices if idx in source_to_feature], dtype=np.int64)
        if train.size and val.size:
            out.append(IndexFold(split_name=split_name, fold=fold.fold, train=train, val=val, heldout_ion=fold.heldout_ion))
    return out


def _random_folds(n: int, split_name: str, folds: int, seed: int) -> list[IndexFold]:
    rng = np.random.default_rng(seed)
    indices = np.arange(n, dtype=np.int64)
    rng.shuffle(indices)
    chunks = np.array_split(indices, folds)
    out = []
    for fold, val in enumerate(chunks):
        train = np.setdiff1d(indices, val, assume_unique=False)
        out.append(IndexFold(split_name=split_name, fold=fold, train=train, val=val, heldout_ion=None))
    return out


def _load_split_specs(config: dict[str, Any], feature_source_indices: list[int], n: int, seed: int) -> list[IndexFold]:
    specs = config.get("split_specs")
    if not specs:
        folds_json = config.get("folds_json")
        split_name = str(config.get("split_name", "split"))
        if folds_json is None:
            raise ValueError("Provide split_specs or folds_json.")
        specs = [{"split_name": split_name, "folds_json": folds_json}]
    out: list[IndexFold] = []
    for spec in specs:
        split_name = str(spec["split_name"])
        if spec.get("random", False):
            out.extend(_random_folds(n, split_name, int(spec.get("folds", 10)), int(spec.get("seed", seed))))
        else:
            out.extend(_index_folds(feature_source_indices, split_name, load_folds(Path(spec["folds_json"]))))
    return out


def _train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: str) -> float:
    model.train()
    loss_fn = nn.MSELoss()
    total = 0.0
    count = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu()) * int(x.shape[0])
        count += int(x.shape[0])
    return total / max(1, count)


def _predict(model: nn.Module, loader: DataLoader, scaler: TargetScaler, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    ys = []
    with torch.no_grad():
        for batch in loader:
            pred = model(batch["x"].to(device)).detach().cpu().numpy()
            preds.append(pred)
            ys.append(batch["y_raw"].numpy())
    pred_scaled = np.concatenate(preds)
    y_true = np.concatenate(ys)
    y_pred = scaler.inverse_values(pred_scaled)
    return y_true, y_pred


def _train_one_fold(
    args: argparse.Namespace,
    config: dict[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    fold: IndexFold,
    progress_enabled: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    pca = PCA(args.pca_variance)
    x_train_pca = pca.fit_transform(x[fold.train])
    x_val_pca = pca.transform(x[fold.val])
    feature_scaler = preprocessing.MinMaxScaler()
    x_train = feature_scaler.fit_transform(x_train_pca).astype(np.float32)
    x_val = feature_scaler.transform(x_val_pca).astype(np.float32)
    target_scaler = TargetScaler.fit(y[fold.train], target=args.target, transform_override=args.target_transform)
    y_train_scaled = target_scaler.transform_values(y[fold.train])
    y_val_scaled = target_scaler.transform_values(y[fold.val])

    train_loader = DataLoader(
        DescriptorDataset(x_train, y_train_scaled, y[fold.train]),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        DescriptorDataset(x_val, y_val_scaled, y[fold.val]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model_kwargs = config.get("model_kwargs", {}) if isinstance(config.get("model_kwargs"), dict) else {}
    model = build_model(args.model_name, input_dim=x.shape[1], **model_kwargs).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_mae = float("inf")
    best_metrics: dict[str, float] | None = None
    best_epoch = 0
    patience_left = args.patience

    epoch_iter = _progress(
        range(1, args.epochs + 1),
        enabled=progress_enabled,
        desc=f"{args.model_name} {args.feature_mode} {fold.split_name} fold {fold.fold}",
        unit="epoch",
        leave=False,
    )
    for _epoch in epoch_iter:
        train_loss = _train_epoch(model, train_loader, optimizer, args.device)
        y_true, y_pred = _predict(model, val_loader, target_scaler, args.device)
        mae = regression_metrics(y_true, y_pred)["mae"]
        if mae < best_mae:
            best_mae = mae
            best_metrics = regression_metrics(y_true, y_pred)
            best_epoch = int(_epoch)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
        if progress_enabled and hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix(train_loss=f"{train_loss:.4f}", val_mae=f"{mae:.4f}", best=f"{best_mae:.4f}")
        interval = max(0, int(args.progress_log_interval))
        if interval and (_epoch == 1 or _epoch % interval == 0 or _epoch == args.epochs or patience_left <= 0):
            _status(
                {
                    "stage": "descriptor_fold_epoch",
                    "model": args.model_name,
                    "feature_mode": args.feature_mode,
                    "split_name": fold.split_name,
                    "fold": fold.fold,
                    "heldout_ion": fold.heldout_ion,
                    "epoch": int(_epoch),
                    "epochs": int(args.epochs),
                    "train_loss": float(train_loss),
                    "val_mae": float(mae),
                    "best_val_mae": float(best_mae),
                    "patience_left": int(patience_left),
                }
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    y_true, y_pred = _predict(model, val_loader, target_scaler, args.device)
    final_metrics = regression_metrics(y_true, y_pred)
    metrics = best_metrics if args.reporting_mode == "best_observed" and best_metrics is not None else final_metrics
    row = {
        "model": args.model_name,
        "feature_mode": args.feature_mode,
        "split_name": fold.split_name,
        "fold": fold.fold,
        "heldout_ion": fold.heldout_ion,
        "train_size": int(fold.train.size),
        "val_size": int(fold.val.size),
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "bias": metrics["bias"],
        "reported_epoch": best_epoch if args.reporting_mode == "best_observed" else args.epochs,
        "reporting_mode": args.reporting_mode,
        "final_epoch_mae": final_metrics["mae"],
        "final_epoch_rmse": final_metrics["rmse"],
        "best_observed_val_mae": best_mae,
        "best_observed_val_epoch": best_epoch,
    }
    payload = {
        "pca": {
            "kind": "sklearn.PCA",
            "n_components": int(pca.n_components_),
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
            "fit_scope": "train_fold_only",
        },
        "feature_scaler": {
            "kind": "sklearn.MinMaxScaler",
            "feature_range": list(feature_scaler.feature_range),
            "fit_scope": "train_fold_only",
        },
        "target_scaler": target_scaler.to_dict(),
    }
    pca_row = {
        "model": args.model_name,
        "feature_mode": args.feature_mode,
        "split_name": fold.split_name,
        "fold": fold.fold,
        "heldout_ion": fold.heldout_ion,
        "train_size": int(fold.train.size),
        "val_size": int(fold.val.size),
        "raw_feature_dim": int(x.shape[1]),
        "pca_variance_target": float(args.pca_variance),
        "pca_components": int(pca.n_components_),
        "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "fit_scope": "train_fold_only",
        "test_participates_in_fit": False,
    }
    return row, {"idx": fold.val, "y_true": y_true, "y_pred": y_pred}, payload, pca_row


def _summarize(metrics_rows: list[dict[str, Any]], prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    groups = sorted({(row["model"], row["feature_mode"], row["split_name"]) for row in metrics_rows})
    for model, feature_mode, split_name in groups:
        fold_rows = [row for row in metrics_rows if (row["model"], row["feature_mode"], row["split_name"]) == (model, feature_mode, split_name)]
        pred_rows = [row for row in prediction_rows if (row["model"], row["feature_mode"], row["split_name"]) == (model, feature_mode, split_name)]
        y_true = np.concatenate([row["y_true"] for row in pred_rows])
        y_pred = np.concatenate([row["y_pred"] for row in pred_rows])
        micro = regression_metrics(y_true, y_pred)
        summary.append(
            {
                "model": model,
                "feature_mode": feature_mode,
                "split_name": split_name,
                "folds": len(fold_rows),
                "mae_macro": float(np.mean([row["mae"] for row in fold_rows])),
                "mae_fold_std": float(np.std([row["mae"] for row in fold_rows])),
                "rmse_micro": micro["rmse"],
                "mae_micro": micro["mae"],
                "r2_micro": micro["r2"],
                "bias_micro": micro["bias"],
                "val_size_total": int(sum(row["val_size"] for row in fold_rows)),
            }
        )
    return summary


def _loio_per_ion(metrics_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in metrics_rows:
        if row.get("heldout_ion"):
            out = dict(row)
            out["ion"] = out.pop("heldout_ion")
            rows.append(out)
    return rows


def _comparison_ready(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_method: dict[tuple[str, str], dict[str, Any]] = {}
    for row in summary:
        key = (row["model"], row["feature_mode"])
        out = by_method.setdefault(
            key,
            {
                "method": row["model"],
                "feature_source": row["feature_mode"],
            },
        )
        split = str(row["split_name"])
        out[f"{split}_mae_macro"] = row["mae_macro"]
        out[f"{split}_mae_micro"] = row["mae_micro"]
    return list(by_method.values())


def _loio_encoding_audit(args: argparse.Namespace, folds: list[IndexFold]) -> list[dict[str, Any]]:
    rows = []
    vocabulary = WORKING_IONS + ["UNKNOWN"]
    for fold in folds:
        if not fold.heldout_ion:
            continue
        rows.append(
            {
                "model": args.model_name,
                "feature_mode": args.feature_mode,
                "split_name": fold.split_name,
                "fold": fold.fold,
                "heldout_ion": fold.heldout_ion,
                "ion_vocabulary": "|".join(vocabulary),
                "heldout_ion_in_vocabulary": fold.heldout_ion in WORKING_IONS,
                "working_ion_encoding": "fixed_global_one_hot_with_unknown_bucket",
                "pca_fit_scope": "train_fold_only",
                "feature_scaler_fit_scope": "train_fold_only",
                "target_scaler_fit_scope": "train_fold_only",
                "test_participates_in_fit": False,
                "train_size": int(fold.train.size),
                "val_size": int(fold.val.size),
            }
        )
    return rows


def _parse_fold_indices(value: str | None) -> set[int] | None:
    if value is None or not value.strip():
        return None
    out: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        out.add(int(item))
    return out


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre.parse_known_args()
    config = load_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Descriptor-rich voltage baselines under strict endpoint splits.", parents=[pre])
    parser.add_argument("--pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--endpoint-jsonl", type=Path, default=Path("data/eform/endpoint_structures.jsonl"))
    parser.add_argument("--energy-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/descriptor_baselines"))
    parser.add_argument("--model-name", choices=["cai_mha_resnet"], default="cai_mha_resnet")
    parser.add_argument(
        "--feature-mode",
        choices=["cai_official", "cai_strict_basic", "descriptor_basic"],
        default="cai_strict_basic",
    )
    parser.add_argument("--target", type=str, default="average_voltage")
    parser.add_argument("--target-transform", type=str, default="identity")
    parser.add_argument("--pca-variance", type=float, default=0.99)
    parser.add_argument("--energy-kind", type=str, default="formation_energy_per_atom")
    parser.add_argument("--ion-reference-source", type=str, default="mp_entry")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit input rows for smoke tests only.")
    parser.add_argument("--only-split", type=str, default=None, help="Run only one split_name from split_specs.")
    parser.add_argument("--fold-indices", type=str, default=None, help="Comma-separated fold ids to run within selected splits.")
    parser.add_argument(
        "--drop-target-derived-fields",
        action="store_true",
        help="Remove capacity_grav and energy_grav from descriptor features to avoid average_voltage-derived target leakage.",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--progress-log-interval", type=int, default=1, help="Print JSON status every N epochs; 0 disables status logs.")
    parser.add_argument("--reporting-mode", choices=["final_epoch", "best_observed"], default="best_observed")
    parser.set_defaults(**config)
    args = parser.parse_args(remaining)
    args.config = pre_args.config
    return args


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    progress_enabled = (not args.no_progress) and tqdm is not None

    rows = load_jsonl(args.pairs)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    endpoint_rows = load_jsonl(args.endpoint_jsonl)
    endpoint_energy = load_energy_cache_optional(args.energy_cache)
    feature_table = build_feature_table(
        rows,
        endpoint_rows,
        mode=args.feature_mode,
        endpoint_energy=endpoint_energy,
        energy_kind=args.energy_kind,
        ion_reference_source=args.ion_reference_source,
        target=args.target,
        seed=args.seed,
        drop_target_derived_fields=args.drop_target_derived_fields,
    )
    feature_audit = expected_feature_audit()
    actual_feature_audit = feature_audit_rows(feature_table.names, args.feature_mode)
    folds = _load_split_specs(config, feature_table.source_indices, int(feature_table.x.shape[0]), args.seed)
    if args.only_split is not None:
        folds = [fold for fold in folds if fold.split_name == args.only_split]
    selected_folds = _parse_fold_indices(args.fold_indices)
    if selected_folds is not None:
        folds = [fold for fold in folds if fold.fold in selected_folds]
    if args.max_folds is not None:
        folds = folds[: args.max_folds]
    is_smoke_run = args.max_samples is not None or args.max_folds is not None or args.epochs <= 0

    print(
        json.dumps(
            {
                "stage": "descriptor_features_ready",
                "model": args.model_name,
                "feature_mode": args.feature_mode,
                "samples": int(feature_table.x.shape[0]),
                "features": int(feature_table.x.shape[1]),
                "folds": len(folds),
                "drop_target_derived_fields": bool(args.drop_target_derived_fields),
                "removed_target_derived_fields": list(TARGET_DERIVED_LEAKAGE_FIELDS) if args.drop_target_derived_fields else [],
                "note": "Feature scalers and target scalers are fit on train folds only.",
            },
            ensure_ascii=False,
        )
    )

    metrics_rows = []
    prediction_rows = []
    scaler_rows = []
    pca_rows = []
    for fold_index, fold in enumerate(_progress(folds, enabled=progress_enabled, desc="descriptor folds", unit="fold"), start=1):
        _status(
            {
                "stage": "descriptor_fold_start",
                "model": args.model_name,
                "feature_mode": args.feature_mode,
                "split_name": fold.split_name,
                "fold": fold.fold,
                "fold_index": fold_index,
                "total_folds": len(folds),
                "heldout_ion": fold.heldout_ion,
                "train_size": int(fold.train.size),
                "val_size": int(fold.val.size),
            }
        )
        metric_row, pred, scaler_payload, pca_row = _train_one_fold(
            args,
            config,
            feature_table.x,
            feature_table.y,
            fold,
            progress_enabled,
        )
        _status(
            {
                "stage": "descriptor_fold_done",
                "model": args.model_name,
                "feature_mode": args.feature_mode,
                "split_name": fold.split_name,
                "fold": fold.fold,
                "fold_index": fold_index,
                "total_folds": len(folds),
                "mae": float(metric_row["mae"]),
                "rmse": float(metric_row["rmse"]),
                "r2": float(metric_row["r2"]),
                "bias": float(metric_row["bias"]),
                "pca_components": int(pca_row["pca_components"]),
            }
        )
        metrics_rows.append(metric_row)
        pca_rows.append(pca_row)
        prediction_rows.append(
            {
                "model": args.model_name,
                "feature_mode": args.feature_mode,
                "split_name": fold.split_name,
                "fold": fold.fold,
                "idx": pred["idx"],
                "y_true": pred["y_true"],
                "y_pred": pred["y_pred"],
            }
        )
        scaler_rows.append({"split_name": fold.split_name, "fold": fold.fold, **scaler_payload})

    summary = _summarize(metrics_rows, prediction_rows)
    loio = _loio_per_ion(metrics_rows)
    loio_audit = _loio_encoding_audit(args, folds)
    comparison = [] if is_smoke_run else _comparison_ready(summary)

    args_payload = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata = {
        "task": "descriptor-rich scalar voltage regression baseline",
        "interpretation": [
            "Descriptor-rich baselines are scalar voltage regressors, not endpoint reaction-pair screening models.",
            "Random/original-style CV results must not be mixed as a fair comparison with strict endpoint splits.",
            "Feature normalization is fit on train folds only.",
            "comparison_ready is emitted only for complete non-smoke runs.",
        ],
        "args": args_payload,
        "is_smoke_run": is_smoke_run,
        "drop_target_derived_fields": bool(args.drop_target_derived_fields),
        "removed_target_derived_fields": list(TARGET_DERIVED_LEAKAGE_FIELDS) if args.drop_target_derived_fields else [],
        "feature_names": feature_table.names,
    }
    serializable_predictions = [
        {
            "model": row["model"],
            "feature_mode": row["feature_mode"],
            "split_name": row["split_name"],
            "fold": row["fold"],
            "idx": row["idx"].astype(int).tolist(),
            "y_true": row["y_true"].astype(float).tolist(),
            "y_pred": row["y_pred"].astype(float).tolist(),
        }
        for row in prediction_rows
    ]

    write_json(args.out_dir / "metrics_summary.json", {"metadata": metadata, "summary": summary})
    write_json(args.out_dir / "metrics_per_fold.json", metrics_rows)
    write_json(args.out_dir / "loio_per_ion.json", loio)
    write_json(args.out_dir / "loio_encoding_audit.json", loio_audit)
    write_json(args.out_dir / "predictions.json", serializable_predictions)
    if not is_smoke_run:
        write_json(args.out_dir / "comparison_ready.json", comparison)
    write_json(args.out_dir / "scalers.json", scaler_rows)
    write_json(args.out_dir / "pca_dim_per_fold.json", pca_rows)
    write_json(args.out_dir / "feature_audit.json", {"expected_modes": feature_audit, "actual_run": actual_feature_audit})
    _write_csv(args.out_dir / "metrics_summary.csv", summary)
    _write_csv(args.out_dir / "metrics_per_fold.csv", metrics_rows)
    _write_csv(args.out_dir / "loio_per_ion.csv", loio)
    _write_csv_with_fields(
        args.out_dir / "loio_encoding_audit.csv",
        loio_audit,
        [
            "model",
            "feature_mode",
            "split_name",
            "fold",
            "heldout_ion",
            "ion_vocabulary",
            "heldout_ion_in_vocabulary",
            "working_ion_encoding",
            "pca_fit_scope",
            "feature_scaler_fit_scope",
            "target_scaler_fit_scope",
            "test_participates_in_fit",
            "train_size",
            "val_size",
        ],
    )
    if not is_smoke_run:
        _write_csv(args.out_dir / "comparison_ready.csv", comparison)
    _write_csv(args.out_dir / "pca_dim_per_fold.csv", pca_rows)
    _write_csv(args.out_dir / "feature_audit.csv", feature_audit)
    _write_csv(args.out_dir / "feature_audit_actual_run.csv", actual_feature_audit)
    print(json.dumps({"summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

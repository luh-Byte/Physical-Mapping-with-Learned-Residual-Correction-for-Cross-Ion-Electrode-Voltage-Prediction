from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from battery_crystalformer.ion_features import ION_FEATURE_DIM
from battery_crystalformer.losses import make_loss
from battery_crystalformer.metrics import regression_metrics
from battery_crystalformer.pair_model import SUPPORTED_HEAD_TYPES, PairRelationRegressor
from battery_crystalformer.targets import TargetScaler
from battery_crystalformer.train_single_task import (
    EMA,
    METRIC_KEYS,
    PairEmbeddingDataset,
    jsonable_args,
    load_config,
    load_embedding_map,
    load_pairs,
    predict,
    warmup_cosine_lambda,
    write_history,
    write_predictions,
)

from .split_protocols import (
    SUPPORTED_SPLITS,
    SplitConfig,
    make_splits,
    prepare_records,
    save_split_artifacts,
)


ION_CONDITIONED_HEADS = {"relation_transformer_v2_ion_dual_plus"}


def _coerce_path(value: Any) -> Path:
    return value if isinstance(value, Path) else Path(value)


def _build_model(args: argparse.Namespace, emb_dim: int) -> PairRelationRegressor:
    use_ion_features = args.ion_condition or args.head_type in ION_CONDITIONED_HEADS
    return PairRelationRegressor(
        embedding_dim=emb_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        relation_layers=args.relation_layers,
        dropout=args.dropout,
        head_type=args.head_type,
        ion_feature_dim=ION_FEATURE_DIM if use_ion_features else 0,
        ion_condition=args.ion_condition,
    )


def _metric_summary(fold_metrics: list[dict[str, Any]], y_true_all: list[np.ndarray], y_pred_all: list[np.ndarray]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_folds": len(fold_metrics),
        "n_total": int(sum(int(row["n"]) for row in fold_metrics)),
    }
    for key in METRIC_KEYS:
        values = np.asarray([float(row[key]) for row in fold_metrics], dtype=float)
        summary[f"{key}_mean"] = float(np.nanmean(values)) if values.size else None
        summary[f"{key}_std"] = float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0
        summary[f"{key}_median"] = float(np.nanmedian(values)) if values.size else None
        summary[f"{key}_macro_average"] = summary[f"{key}_mean"]
    if y_true_all and y_pred_all:
        micro = regression_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))
        for key, value in micro.items():
            summary[f"{key}_micro_average"] = float(value)
    return summary


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _train_one_fold(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    emb_dim: int,
    fold: dict[str, Any],
    target_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    train_rows = [rows[i] for i in fold["train_indices"]]
    val_rows = [rows[i] for i in fold["val_indices"]]
    transform_override = None if args.target_transform == "default" else args.target_transform
    target_values = np.asarray([float(row[args.target]) for row in train_rows], dtype=np.float64)
    scaler = TargetScaler.fit(target_values, args.target, transform_override)

    use_ion_features = args.ion_condition or args.head_type in ION_CONDITIONED_HEADS
    train_ds = PairEmbeddingDataset(train_rows, embeddings, args.target, scaler, use_ion_features=use_ion_features)
    val_ds = PairEmbeddingDataset(val_rows, embeddings, args.target, scaler, use_ion_features=use_ion_features)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = _build_model(args, emb_dim).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * max(1, len(train_loader)))
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_lambda(warmup_steps, total_steps))
    amp = (not args.no_amp) and str(args.device).startswith("cuda")
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ema = EMA(model, args.ema_decay)
    loss_fn = make_loss(args.loss, smooth_l1_beta=args.smooth_l1_beta, auxiliary_weight=args.auxiliary_loss_weight)

    best = {"mae": float("inf")}
    best_epoch = 0
    best_state = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            charged = batch["charged"].to(args.device)
            discharged = batch["discharged"].to(args.device)
            ion_features = batch.get("ion_features")
            if ion_features is not None:
                ion_features = ion_features.to(args.device)
            y = batch["y"].to(args.device)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = loss_fn(model(charged, discharged, ion_features=ion_features), y)
            batch_size = int(y.shape[0])
            train_loss_sum += float(loss.detach().cpu()) * batch_size
            train_seen += batch_size
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            scheduler.step()
            ema.update(model)

        ema_model = deepcopy(model)
        ema.copy_to(ema_model)
        y_true_epoch, y_pred_epoch = predict(ema_model, val_loader, scaler, args.device, amp=amp)
        metrics = regression_metrics(y_true_epoch, y_pred_epoch)
        if metrics["mae"] < best["mae"]:
            best = metrics
            best_epoch = epoch
            best_state = deepcopy(ema_model.state_dict())
        row = {
            "fold": fold["fold"],
            "epoch": epoch,
            "train_loss_scaled": train_loss_sum / max(1, train_seen),
            "lr": float(scheduler.get_last_lr()[0]),
            **{f"val_{key}": metrics[key] for key in METRIC_KEYS},
        }
        history.append(row)
        print(
            f"split={args.split_name} fold={fold['fold']} epoch={epoch} "
            f"val_mae={metrics['mae']:.6g} rmse={metrics['rmse']:.6g} "
            f"bias={metrics['bias']:.6g} r2={metrics['r2']:.6g}"
        )

    if best_state is None:
        raise RuntimeError(f"No best model state for fold {fold['fold']}")
    fold_dir = target_dir / f"{args.split_name}_fold{fold['fold']}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_model = _build_model(args, emb_dim).to(args.device)
    best_model.load_state_dict(best_state)
    y_true, y_pred = predict(best_model, val_loader, scaler, args.device, amp=amp)

    torch.save(
        {
            "model": best_state,
            "args": jsonable_args(args),
            "target_scaler": scaler.to_dict(),
            "best_metrics_physical_units": best,
            "best_epoch": best_epoch,
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "fold": fold,
        },
        fold_dir / "best.pt",
    )
    write_history(fold_dir / "history.csv", history)
    write_predictions(fold_dir / "val_predictions.csv", val_rows, y_true, y_pred)
    with (fold_dir / "split_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(fold, handle, ensure_ascii=False, indent=2)
    metrics_row = {
        "split_name": args.split_name,
        "fold": fold["fold"],
        "target": args.target,
        "n": len(val_rows),
        "train_size": len(train_rows),
        "best_epoch": best_epoch,
        **best,
    }
    if "heldout_ion" in fold:
        metrics_row["heldout_ion"] = fold["heldout_ion"]
    with (fold_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                **metrics_row,
                "target_scaler": scaler.to_dict(),
                "head_type": args.head_type,
                "ion_condition": bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS),
                "metrics_in_physical_units": METRIC_KEYS,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    return metrics_row, y_true, y_pred


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    config = load_config(pre_args.config)

    default_split_name = config.get("split_name", config.get("split", "group_formula"))
    parser = argparse.ArgumentParser(
        description="Evaluate a Crystalformer paired-endpoint architecture under strict split protocols.",
        parents=[pre_parser],
    )
    parser.add_argument("--pairs", type=Path, default=Path("data/crystalformer/battery_endpoint_pairs.jsonl"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/crystalformer/endpoint_embeddings.npz"))
    parser.add_argument("--target", type=str, default="average_voltage")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/evaluation/crystalformer/best_model_voltage_group_formula"))
    parser.add_argument("--split-name", choices=sorted(SUPPORTED_SPLITS), default=default_split_name)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--min-val-size", type=int, default=1)
    parser.add_argument("--min-group-size", type=int, default=1)
    parser.add_argument("--no-shuffle-groups", action="store_true")
    parser.add_argument("--allow-hard-leakage", action="store_true")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional smoke-test limit.")
    parser.add_argument("--epochs", type=int, default=230)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    parser.add_argument("--weight-decay", type=float, default=6e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--relation-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument(
        "--head-type",
        choices=sorted(SUPPORTED_HEAD_TYPES),
        default="relation_transformer_v2_ion_dual_plus",
    )
    parser.add_argument("--ion-condition", action="store_true")
    parser.add_argument("--loss", choices=["smooth_l1", "l1", "mse", "l1_mse", "l1_smooth_l1"], default="l1_smooth_l1")
    parser.add_argument("--smooth-l1-beta", type=float, default=0.5)
    parser.add_argument("--auxiliary-loss-weight", type=float, default=0.1)
    parser.add_argument("--target-transform", choices=["default", "identity", "log1p", "signed_log1p"], default="default")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.set_defaults(**{key: value for key, value in config.items() if key != "split"})
    args = parser.parse_args(remaining)
    if "split" in config and "--split-name" not in remaining and "split_name" not in config:
        args.split_name = config["split"]
    args.config = pre_args.config
    args.pairs = _coerce_path(args.pairs)
    args.embeddings = _coerce_path(args.embeddings)
    args.out_dir = _coerce_path(args.out_dir)

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rows = load_pairs(args.pairs, args.target)
    embeddings = load_embedding_map(args.embeddings)
    rows = [row for row in rows if row["charge_endpoint_id"] in embeddings and row["discharge_endpoint_id"] in embeddings]
    if not rows:
        raise RuntimeError("No trainable rows after matching pairs to endpoint embeddings.")
    emb_dim = int(next(iter(embeddings.values())).shape[0])
    prepared_records, warnings = prepare_records(rows)

    cfg = SplitConfig(
        name=args.split_name,
        n_folds=args.folds,
        seed=args.seed,
        target=args.target,
        min_val_size=args.min_val_size,
        min_group_size=args.min_group_size,
        strict_leakage_check=not args.allow_hard_leakage,
        shuffle_groups=not args.no_shuffle_groups,
    )
    folds, group_meta = make_splits(prepared_records, cfg)
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    target_dir = args.out_dir / args.target
    split_dir = target_dir / "splits"
    target_dir.mkdir(parents=True, exist_ok=True)
    save_split_artifacts(prepared_records, folds, cfg, group_meta, warnings, split_dir)
    run_config = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "args": jsonable_args(args),
        "embedding_dim": emb_dim,
        "usable_pair_count": len(rows),
        "metrics_in_physical_units": METRIC_KEYS,
        "split_protocol": args.split_name,
        "group_meta": group_meta,
        "ion_condition": bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS),
    }
    with (target_dir / f"{args.split_name}_run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)

    fold_metrics: list[dict[str, Any]] = []
    y_true_all: list[np.ndarray] = []
    y_pred_all: list[np.ndarray] = []
    for fold in folds:
        metrics_row, y_true, y_pred = _train_one_fold(args, rows, embeddings, emb_dim, fold, target_dir)
        fold_metrics.append(metrics_row)
        y_true_all.append(y_true)
        y_pred_all.append(y_pred)

    summary = _metric_summary(fold_metrics, y_true_all, y_pred_all)
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["split_name"] = args.split_name
    summary["target"] = args.target
    summary["head_type"] = args.head_type
    summary["ion_condition"] = bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS)
    with (target_dir / "metrics_per_fold.json").open("w", encoding="utf-8") as handle:
        json.dump(fold_metrics, handle, ensure_ascii=False, indent=2)
    _write_metrics_csv(target_dir / "metrics_per_fold.csv", fold_metrics)
    with (target_dir / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

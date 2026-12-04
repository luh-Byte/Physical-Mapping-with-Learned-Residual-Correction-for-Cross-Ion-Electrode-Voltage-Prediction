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
from torch.utils.data import DataLoader, Dataset

from .evaluation.native_energy_reconstruct import load_energy_cache, reconstruct_row
from .evaluation.split_protocols import SplitConfig, make_splits, prepare_records, save_split_artifacts
from .ion_features import ION_FEATURE_DIM, working_ion_features
from .losses import make_loss
from .metrics import regression_metrics
from .pair_model import SUPPORTED_HEAD_TYPES, PairRelationRegressor
from .targets import TargetScaler
from .train_single_task import EMA, jsonable_args, load_config, load_embedding_map, load_pairs, warmup_cosine_lambda


METRIC_KEYS = ["mae", "rmse", "bias", "r2"]
PATH_ARG_NAMES = ["pairs", "embeddings", "energy_cache", "out_dir"]
ION_CONDITIONED_HEADS = {"relation_transformer_v2_ion_dual_plus"}


class ResidualCorrectionDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        embeddings: dict[str, np.ndarray],
        residual_scaler: TargetScaler,
    ) -> None:
        self.rows = rows
        self.embeddings = embeddings
        self.residual_raw = np.asarray([float(row["residual_true"]) for row in rows], dtype=np.float64)
        self.residual_scaled = residual_scaler.transform_values(self.residual_raw)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        return {
            "charged": torch.tensor(self.embeddings[row["charge_endpoint_id"]], dtype=torch.float32),
            "discharged": torch.tensor(self.embeddings[row["discharge_endpoint_id"]], dtype=torch.float32),
            "ion_features": torch.tensor(working_ion_features(row.get("working_ion")), dtype=torch.float32),
            "formula_voltage": torch.tensor(float(row["formula_voltage"]), dtype=torch.float32),
            "true_voltage": torch.tensor(float(row["average_voltage"]), dtype=torch.float32),
            "residual_scaled": torch.tensor(self.residual_scaled[idx], dtype=torch.float32),
        }


def coerce_path_args(args: argparse.Namespace) -> argparse.Namespace:
    for name in PATH_ARG_NAMES:
        value = getattr(args, name)
        if value is not None and not isinstance(value, Path):
            setattr(args, name, Path(value))
    return args


def build_residual_rows(
    rows: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    endpoint_energy: dict[str, float],
    energy_kind: str,
    ion_reference_source: str,
    target: str,
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        charge_id = row.get("charge_endpoint_id")
        discharge_id = row.get("discharge_endpoint_id")
        if charge_id not in embeddings or discharge_id not in embeddings:
            continue
        if charge_id not in endpoint_energy or discharge_id not in endpoint_energy:
            continue
        try:
            reconstructed = reconstruct_row(row, endpoint_energy, energy_kind, ion_reference_source)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        formula_voltage = float(reconstructed["average_voltage_pred"])
        true_voltage = float(row[target])
        if not np.isfinite(formula_voltage) or not np.isfinite(true_voltage):
            continue
        out_row = dict(row)
        out_row["formula_voltage"] = formula_voltage
        out_row["residual_true"] = true_voltage - formula_voltage
        out.append(out_row)
    return out


def build_model(args: argparse.Namespace, emb_dim: int) -> PairRelationRegressor:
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


def predict(
    model: PairRelationRegressor,
    loader: DataLoader,
    residual_scaler: TargetScaler,
    device: str,
    amp: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    true_voltage, formula_voltage, residual_pred = [], [], []
    with torch.no_grad():
        for batch in loader:
            charged = batch["charged"].to(device)
            discharged = batch["discharged"].to(device)
            ion_features = batch["ion_features"].to(device)
            with torch.autocast(device_type="cuda", enabled=amp and device.startswith("cuda")):
                pred_scaled = model(charged, discharged, ion_features=ion_features)
            residual_pred.append(residual_scaler.inverse_values(pred_scaled.detach().cpu().numpy()))
            formula_voltage.append(batch["formula_voltage"].numpy())
            true_voltage.append(batch["true_voltage"].numpy())
    formula_arr = np.concatenate(formula_voltage)
    residual_arr = np.concatenate(residual_pred)
    true_arr = np.concatenate(true_voltage)
    return {
        "true_voltage": true_arr,
        "formula_voltage": formula_arr,
        "residual_pred": residual_arr,
        "hybrid_voltage": formula_arr + residual_arr,
    }


def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(path: Path, rows: list[dict[str, Any]], arrays: dict[str, np.ndarray]) -> None:
    fieldnames = [
        "pair_id",
        "battery_id",
        "working_ion",
        "formula_charge",
        "formula_discharge",
        "average_voltage_true",
        "formula_voltage",
        "hybrid_voltage",
        "formula_error",
        "hybrid_error",
        "residual_true",
        "residual_pred",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, row in enumerate(rows):
            true_v = float(arrays["true_voltage"][idx])
            formula_v = float(arrays["formula_voltage"][idx])
            hybrid_v = float(arrays["hybrid_voltage"][idx])
            writer.writerow(
                {
                    "pair_id": row.get("pair_id"),
                    "battery_id": row.get("battery_id"),
                    "working_ion": row.get("working_ion"),
                    "formula_charge": row.get("formula_charge"),
                    "formula_discharge": row.get("formula_discharge"),
                    "average_voltage_true": true_v,
                    "formula_voltage": formula_v,
                    "hybrid_voltage": hybrid_v,
                    "formula_error": formula_v - true_v,
                    "hybrid_error": hybrid_v - true_v,
                    "residual_true": float(row["residual_true"]),
                    "residual_pred": float(arrays["residual_pred"][idx]),
                }
            )


def metric_summary(fold_metrics: list[dict[str, Any]], formula_all: list[tuple[np.ndarray, np.ndarray]], hybrid_all: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_folds": len(fold_metrics), "n_total": int(sum(row["n"] for row in fold_metrics))}
    for prefix in ("formula", "hybrid"):
        for key in METRIC_KEYS:
            values = np.asarray([float(row[f"{prefix}_{key}"]) for row in fold_metrics], dtype=float)
            summary[f"{prefix}_{key}_mean"] = float(np.nanmean(values))
            summary[f"{prefix}_{key}_std"] = float(np.nanstd(values, ddof=1)) if values.size > 1 else 0.0
    if formula_all:
        y_true = np.concatenate([item[0] for item in formula_all])
        y_pred = np.concatenate([item[1] for item in formula_all])
        for key, value in regression_metrics(y_true, y_pred).items():
            summary[f"formula_{key}_micro_average"] = float(value)
    if hybrid_all:
        y_true = np.concatenate([item[0] for item in hybrid_all])
        y_pred = np.concatenate([item[1] for item in hybrid_all])
        for key, value in regression_metrics(y_true, y_pred).items():
            summary[f"hybrid_{key}_micro_average"] = float(value)
    summary["hybrid_mae_improvement_mean"] = summary["formula_mae_mean"] - summary["hybrid_mae_mean"]
    return summary


def train_one_fold(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    embeddings: dict[str, np.ndarray],
    emb_dim: int,
    fold: dict[str, Any],
    target_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    train_rows = [rows[i] for i in fold["train_indices"]]
    val_rows = [rows[i] for i in fold["val_indices"]]
    residual_scaler = TargetScaler.fit(np.asarray([float(row["residual_true"]) for row in train_rows]), "residual", "identity")
    train_ds = ResidualCorrectionDataset(train_rows, embeddings, residual_scaler)
    val_ds = ResidualCorrectionDataset(val_rows, embeddings, residual_scaler)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(args, emb_dim).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * max(1, len(train_loader)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_lambda(int(total_steps * args.warmup_ratio), total_steps))
    amp = (not args.no_amp) and str(args.device).startswith("cuda")
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ema = EMA(model, args.ema_decay)
    loss_fn = make_loss(args.loss, smooth_l1_beta=args.smooth_l1_beta, auxiliary_weight=args.auxiliary_loss_weight)
    best = {"hybrid_mae": float("inf")}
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
            ion_features = batch["ion_features"].to(args.device)
            target = batch["residual_scaled"].to(args.device)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = loss_fn(model(charged, discharged, ion_features=ion_features), target)
            batch_size = int(target.shape[0])
            train_loss_sum += float(loss.detach().cpu()) * batch_size
            train_seen += batch_size
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            scheduler.step()
            ema.update(model)

        ema_model = deepcopy(model)
        ema.copy_to(ema_model)
        arrays = predict(ema_model, val_loader, residual_scaler, args.device, amp)
        formula_metrics = regression_metrics(arrays["true_voltage"], arrays["formula_voltage"])
        hybrid_metrics = regression_metrics(arrays["true_voltage"], arrays["hybrid_voltage"])
        if hybrid_metrics["mae"] < best["hybrid_mae"]:
            best = {f"formula_{key}": formula_metrics[key] for key in METRIC_KEYS}
            best.update({f"hybrid_{key}": hybrid_metrics[key] for key in METRIC_KEYS})
            best_epoch = epoch
            best_state = deepcopy(ema_model.state_dict())
        row = {
            "fold": fold["fold"],
            "epoch": epoch,
            "train_loss_scaled": train_loss_sum / max(1, train_seen),
            "lr": float(scheduler.get_last_lr()[0]),
            **{f"formula_{key}": formula_metrics[key] for key in METRIC_KEYS},
            **{f"hybrid_{key}": hybrid_metrics[key] for key in METRIC_KEYS},
        }
        history.append(row)
        print(
            f"split={args.split_name} fold={fold['fold']} epoch={epoch} "
            f"formula_mae={formula_metrics['mae']:.6g} hybrid_mae={hybrid_metrics['mae']:.6g}"
        )

    if best_state is None:
        raise RuntimeError(f"No best model state for fold {fold['fold']}")
    fold_dir = target_dir / f"{args.split_name}_fold{fold['fold']}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_model = build_model(args, emb_dim).to(args.device)
    best_model.load_state_dict(best_state)
    arrays = predict(best_model, val_loader, residual_scaler, args.device, amp)
    write_history(fold_dir / "history.csv", history)
    write_predictions(fold_dir / "val_predictions.csv", val_rows, arrays)
    with (fold_dir / "split_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(fold, handle, ensure_ascii=False, indent=2)
    torch.save(
        {
            "model": best_state,
            "args": jsonable_args(args),
            "residual_scaler": residual_scaler.to_dict(),
            "best_metrics_physical_units": best,
            "best_epoch": best_epoch,
            "train_size": len(train_rows),
            "val_size": len(val_rows),
            "fold": fold,
        },
        fold_dir / "best.pt",
    )
    metrics_row = {
        "split_name": args.split_name,
        "fold": fold["fold"],
        "n": len(val_rows),
        "train_size": len(train_rows),
        "best_epoch": best_epoch,
        **best,
    }
    if "heldout_ion" in fold:
        metrics_row["heldout_ion"] = fold["heldout_ion"]
    with (fold_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_row, handle, ensure_ascii=False, indent=2)
    return metrics_row, arrays


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre_parser.parse_known_args()
    config = load_config(pre_args.config)
    default_split = config.get("split_name", config.get("split", "group_formula"))

    parser = argparse.ArgumentParser(description="Train voltage residual correction on top of backbone formula voltage.", parents=[pre_parser])
    parser.add_argument("--pairs", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/crystalformer/endpoint_embeddings.npz"))
    parser.add_argument("--energy-cache", type=Path, default=Path("data/crystalformer/endpoint_native_eform_energy.npz"))
    parser.add_argument("--target", choices=["average_voltage"], default="average_voltage")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/crystalformer/residual_correction/group_formula"))
    parser.add_argument("--head-type", choices=sorted(SUPPORTED_HEAD_TYPES), default="relation_transformer_v2_ion_dual_plus")
    parser.add_argument("--energy-kind", choices=["formation_energy_per_atom", "total_energy_per_atom", "total_energy_per_structure"], default="formation_energy_per_atom")
    parser.add_argument("--ion-reference-source", choices=["mp_entry", "zero"], default="mp_entry")
    parser.add_argument("--split-name", choices=["group_formula", "endpoint_disjoint", "framework_disjoint", "chemsys_disjoint", "leave_one_ion_out"], default=default_split)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=230)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1.4e-4)
    parser.add_argument("--weight-decay", type=float, default=6e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--relation-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--ion-condition", action="store_true")
    parser.add_argument("--loss", choices=["smooth_l1", "l1", "mse", "l1_mse", "l1_smooth_l1"], default="l1_smooth_l1")
    parser.add_argument("--smooth-l1-beta", type=float, default=0.5)
    parser.add_argument("--auxiliary-loss-weight", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--min-val-size", type=int, default=1)
    parser.add_argument("--min-group-size", type=int, default=1)
    parser.add_argument("--no-shuffle-groups", action="store_true")
    parser.add_argument("--allow-hard-leakage", action="store_true")
    parser.set_defaults(**{key: value for key, value in config.items() if key != "split"})
    args = coerce_path_args(parser.parse_args(remaining))
    if "split" in config and "--split-name" not in remaining and "split_name" not in config:
        args.split_name = config["split"]
    args.config = pre_args.config

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    endpoint_energy = load_energy_cache(args.energy_cache)
    if endpoint_energy is None:
        raise RuntimeError(f"Energy cache not found: {args.energy_cache}. Run battery-eval-native-energy first.")
    pairs = load_pairs(args.pairs, args.target)
    embeddings = load_embedding_map(args.embeddings)
    rows = build_residual_rows(pairs, embeddings, endpoint_energy, args.energy_kind, args.ion_reference_source, args.target)
    if not rows:
        raise RuntimeError("No trainable rows after matching pairs, embeddings, and endpoint energy cache.")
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
    formula_baseline = regression_metrics(
        np.asarray([float(row["average_voltage"]) for row in rows], dtype=float),
        np.asarray([float(row["formula_voltage"]) for row in rows], dtype=float),
    )
    run_config = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "hybrid_residual_correction",
        "head_type": args.head_type,
        "target": args.target,
        "args": jsonable_args(args),
        "embedding_dim": emb_dim,
        "usable_pair_count": len(rows),
        "formula_baseline_all_rows": formula_baseline,
        "metrics_in_physical_units": METRIC_KEYS,
        "split_protocol": args.split_name,
        "group_meta": group_meta,
    }
    with (target_dir / f"{args.split_name}_run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)

    fold_metrics: list[dict[str, Any]] = []
    formula_all: list[tuple[np.ndarray, np.ndarray]] = []
    hybrid_all: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in folds:
        metrics_row, arrays = train_one_fold(args, rows, embeddings, emb_dim, fold, target_dir)
        fold_metrics.append(metrics_row)
        formula_all.append((arrays["true_voltage"], arrays["formula_voltage"]))
        hybrid_all.append((arrays["true_voltage"], arrays["hybrid_voltage"]))

    summary = metric_summary(fold_metrics, formula_all, hybrid_all)
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["split_name"] = args.split_name
    summary["mode"] = "hybrid_residual_correction"
    with (target_dir / "metrics_per_fold.json").open("w", encoding="utf-8") as handle:
        json.dump(fold_metrics, handle, ensure_ascii=False, indent=2)
    with (target_dir / "metrics_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

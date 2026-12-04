from __future__ import annotations

import argparse
import csv
import json
import math
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import DataLoader, Dataset

from .ion_features import ION_FEATURE_DIM, working_ion_features
from .losses import make_loss
from .metrics import regression_metrics
from .pair_model import SUPPORTED_HEAD_TYPES, PairRelationRegressor
from .targets import TargetScaler


METRIC_KEYS = ["mae", "rmse", "bias", "r2"]
PATH_ARG_NAMES = ["pairs", "embeddings", "out_dir"]
ION_CONDITIONED_HEADS = {"relation_transformer_v2_ion_dual_plus"}


class PairEmbeddingDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        embeddings: dict[str, np.ndarray],
        target: str,
        scaler: TargetScaler,
        use_ion_features: bool = False,
    ) -> None:
        self.rows = rows
        self.embeddings = embeddings
        self.target = target
        self.use_ion_features = use_ion_features
        y = np.array([float(row[target]) for row in rows], dtype=np.float64)
        self.y_scaled = scaler.transform_values(y)
        self.y_raw = y.astype(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        item = {
            "charged": torch.tensor(self.embeddings[row["charge_endpoint_id"]], dtype=torch.float32),
            "discharged": torch.tensor(self.embeddings[row["discharge_endpoint_id"]], dtype=torch.float32),
            "y": torch.tensor(self.y_scaled[idx], dtype=torch.float32),
            "y_raw": torch.tensor(self.y_raw[idx], dtype=torch.float32),
        }
        if self.use_ion_features:
            item["ion_features"] = torch.tensor(working_ion_features(row.get("working_ion")), dtype=torch.float32)
        return item


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    def update(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            state = model.state_dict()
            for key, value in self.shadow.items():
                value.mul_(self.decay).add_(state[key].detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: torch.nn.Module) -> None:
        state = model.state_dict()
        state.update(self.shadow)
        model.load_state_dict(state)


def load_pairs(path: Path, target: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get(target)
            if value is None or not np.isfinite(float(value)):
                continue
            rows.append(row)
    return rows


def load_embedding_map(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return {str(key): emb for key, emb in zip(data["endpoint_ids"], data["embeddings"])}


def make_splits(rows: list[dict], n_splits: int, split: str, seed: int):
    idx = np.arange(len(rows))
    if split == "random":
        yield from KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx)
        return
    groups = np.array([row.get("group_formula") or row.get("battery_formula") or row.get("pair_id") for row in rows])
    group_count = len(set(groups.tolist()))
    n_splits = min(n_splits, group_count)
    yield from GroupKFold(n_splits=n_splits).split(idx, groups=groups)


def warmup_cosine_lambda(warmup_steps: int, total_steps: int):
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


def predict(model: torch.nn.Module, loader: DataLoader, scaler: TargetScaler, device: str, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pred_scaled = []
    y_raw = []
    with torch.no_grad():
        for batch in loader:
            charged = batch["charged"].to(device)
            discharged = batch["discharged"].to(device)
            ion_features = batch.get("ion_features")
            if ion_features is not None:
                ion_features = ion_features.to(device)
            with torch.autocast(device_type="cuda", enabled=amp and device.startswith("cuda")):
                pred = model(charged, discharged, ion_features=ion_features)
            pred_scaled.append(pred.detach().cpu().numpy())
            y_raw.append(batch["y_raw"].numpy())
    pred_raw = scaler.inverse_values(np.concatenate(pred_scaled))
    true_raw = np.concatenate(y_raw)
    return true_raw, pred_raw


def evaluate(model: torch.nn.Module, loader: DataLoader, scaler: TargetScaler, device: str, amp: bool) -> dict:
    true_raw, pred_raw = predict(model, loader, scaler, device, amp)
    return regression_metrics(true_raw, pred_raw)


def jsonable_args(args: argparse.Namespace) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def load_config(path: Path | None) -> dict:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def coerce_path_args(args: argparse.Namespace) -> argparse.Namespace:
    for name in PATH_ARG_NAMES:
        value = getattr(args, name)
        if not isinstance(value, Path):
            setattr(args, name, Path(value))
    return args


def write_history(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(path: Path, rows: list[dict], y_true: np.ndarray, y_pred: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "pair_id",
            "battery_id",
            "working_ion",
            "battery_formula",
            "formula_charge",
            "formula_discharge",
            "group_formula",
            "y_true",
            "y_pred",
            "error",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, true, pred in zip(rows, y_true, y_pred):
            writer.writerow(
                {
                    "pair_id": row.get("pair_id"),
                    "battery_id": row.get("battery_id"),
                    "working_ion": row.get("working_ion"),
                    "battery_formula": row.get("battery_formula"),
                    "formula_charge": row.get("formula_charge"),
                    "formula_discharge": row.get("formula_discharge"),
                    "group_formula": row.get("group_formula"),
                    "y_true": float(true),
                    "y_pred": float(pred),
                    "error": float(pred - true),
                }
            )


def write_split_manifest(path: Path, train_rows: list[dict], val_rows: list[dict]) -> None:
    payload = {
        "train_pair_ids": [row.get("pair_id") for row in train_rows],
        "val_pair_ids": [row.get("pair_id") for row in val_rows],
        "train_groups": sorted({str(row.get("group_formula")) for row in train_rows}),
        "val_groups": sorted({str(row.get("group_formula")) for row in val_rows}),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None, help="JSON config file. CLI args override config values.")
    pre_args, remaining = pre_parser.parse_known_args()
    config = load_config(pre_args.config)

    parser = argparse.ArgumentParser(
        description="Single-task battery property training on cached Crystalformer endpoint embeddings.",
        parents=[pre_parser],
    )
    parser.add_argument("--pairs", type=Path, default=Path("data/crystalformer/battery_endpoint_pairs.jsonl"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/crystalformer/endpoint_embeddings.npz"))
    parser.add_argument("--target", type=str, default="average_voltage")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/crystalformer/best_model_voltage_group_formula"))
    parser.add_argument("--split", choices=["group_formula", "random"], default="group_formula")
    parser.add_argument("--folds", type=int, default=5)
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
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.set_defaults(**config)
    args = coerce_path_args(parser.parse_args(remaining))
    args.config = pre_args.config

    started_at = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    rows = load_pairs(args.pairs, args.target)
    embeddings = load_embedding_map(args.embeddings)
    rows = [row for row in rows if row["charge_endpoint_id"] in embeddings and row["discharge_endpoint_id"] in embeddings]
    if not rows:
        raise RuntimeError("No trainable rows after matching pairs to endpoint embeddings.")
    emb_dim = next(iter(embeddings.values())).shape[0]

    target_dir = args.out_dir / args.target
    target_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "started_at_utc": started_at,
        "args": jsonable_args(args),
        "embedding_dim": int(emb_dim),
        "usable_pair_count": len(rows),
        "unique_charge_endpoints": len({row["charge_endpoint_id"] for row in rows}),
        "unique_discharge_endpoints": len({row["discharge_endpoint_id"] for row in rows}),
        "unique_groups": len({row.get("group_formula") for row in rows}),
        "metrics_in_physical_units": METRIC_KEYS,
        "ion_condition": bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS),
    }
    with (target_dir / f"{args.split}_run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)

    all_metrics = []
    for fold, (train_idx, val_idx) in enumerate(make_splits(rows, args.folds, args.split, args.seed)):
        train_rows = [rows[i] for i in train_idx]
        val_rows = [rows[i] for i in val_idx]
        transform_override = None if args.target_transform == "default" else args.target_transform
        scaler = TargetScaler.fit(np.array([float(row[args.target]) for row in train_rows]), args.target, transform_override)
        use_ion_features = args.ion_condition or args.head_type in ION_CONDITIONED_HEADS
        train_ds = PairEmbeddingDataset(train_rows, embeddings, args.target, scaler, use_ion_features=use_ion_features)
        val_ds = PairEmbeddingDataset(val_rows, embeddings, args.target, scaler, use_ion_features=use_ion_features)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        model = PairRelationRegressor(
            embedding_dim=emb_dim,
            hidden_dim=args.hidden_dim,
            heads=args.heads,
            relation_layers=args.relation_layers,
            dropout=args.dropout,
            head_type=args.head_type,
            ion_feature_dim=ION_FEATURE_DIM if use_ion_features else 0,
            ion_condition=args.ion_condition,
        ).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        total_steps = max(1, args.epochs * len(train_loader))
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine_lambda(warmup_steps, total_steps))
        scaler_amp = torch.cuda.amp.GradScaler(enabled=(not args.no_amp) and args.device.startswith("cuda"))
        ema = EMA(model, args.ema_decay)
        loss_fn = make_loss(args.loss, smooth_l1_beta=args.smooth_l1_beta, auxiliary_weight=args.auxiliary_loss_weight)
        best = {"mae": float("inf")}
        best_epoch = 0
        best_state = None
        history = []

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
                with torch.autocast(device_type="cuda", enabled=(not args.no_amp) and args.device.startswith("cuda")):
                    loss = loss_fn(model(charged, discharged, ion_features=ion_features), y)
                batch_size = int(y.shape[0])
                train_loss_sum += float(loss.detach().cpu()) * batch_size
                train_seen += batch_size
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
                scheduler.step()
                ema.update(model)

            ema_model = deepcopy(model)
            ema.copy_to(ema_model)
            metrics = evaluate(ema_model, val_loader, scaler, args.device, amp=not args.no_amp)
            if metrics["mae"] < best["mae"]:
                best = metrics
                best_epoch = epoch
                best_state = deepcopy(ema_model.state_dict())
            row = {
                "fold": fold,
                "epoch": epoch,
                "train_loss_scaled": train_loss_sum / max(1, train_seen),
                "lr": float(scheduler.get_last_lr()[0]),
                **{f"val_{key}": metrics[key] for key in METRIC_KEYS},
            }
            history.append(row)
            print(
                f"fold={fold} epoch={epoch} val_mae={metrics['mae']:.6g} "
                f"rmse={metrics['rmse']:.6g} bias={metrics['bias']:.6g} r2={metrics['r2']:.6g}"
            )

        fold_dir = target_dir / f"{args.split}_fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        best_model = PairRelationRegressor(
            embedding_dim=emb_dim,
            hidden_dim=args.hidden_dim,
            heads=args.heads,
            relation_layers=args.relation_layers,
            dropout=args.dropout,
            head_type=args.head_type,
            ion_feature_dim=ION_FEATURE_DIM if use_ion_features else 0,
            ion_condition=args.ion_condition,
        ).to(args.device)
        best_model.load_state_dict(best_state)
        y_true, y_pred = predict(best_model, val_loader, scaler, args.device, amp=not args.no_amp)
        torch.save(
            {
                "model": best_state,
                "args": jsonable_args(args),
                "target_scaler": scaler.to_dict(),
                "best_metrics_physical_units": best,
                "best_epoch": best_epoch,
                "train_size": len(train_rows),
                "val_size": len(val_rows),
            },
            fold_dir / "best.pt",
        )
        write_history(fold_dir / "history.csv", history)
        write_predictions(fold_dir / "val_predictions.csv", val_rows, y_true, y_pred)
        write_split_manifest(fold_dir / "split_manifest.json", train_rows, val_rows)
        with (fold_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "fold": fold,
                    "target": args.target,
                    "split": args.split,
                    "head_type": args.head_type,
                    "ion_condition": bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS),
                    "best_epoch": best_epoch,
                    "train_size": len(train_rows),
                    "val_size": len(val_rows),
                    "target_scaler": scaler.to_dict(),
                    "best_metrics_physical_units": best,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        all_metrics.append({**best, "fold": fold, "best_epoch": best_epoch, "train_size": len(train_rows), "val_size": len(val_rows)})

    summary = {}
    for key in METRIC_KEYS:
        values = np.array([m[key] for m in all_metrics], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.nanmean(values))
        summary[f"{key}_std"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    with (target_dir / f"{args.split}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "target": args.target,
                "split": args.split,
                "head_type": args.head_type,
                "ion_condition": bool(args.ion_condition or args.head_type in ION_CONDITIONED_HEADS),
                "fold_metrics": all_metrics,
                "summary": summary,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

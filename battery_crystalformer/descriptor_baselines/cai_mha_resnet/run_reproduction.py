from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Composition
from sklearn import preprocessing
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from battery_crystalformer.descriptor_baselines.features import ENCODE_FORMULA


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _status(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False), flush=True)


class Bottleneck1D(nn.Module):
    def __init__(self, in_channel: int, med_channel: int, out_channel: int, downsample: bool = False) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.layer = nn.Sequential(
            nn.Conv1d(in_channel, med_channel, 1, stride),
            nn.BatchNorm1d(med_channel),
            nn.ReLU(),
            nn.Conv1d(med_channel, med_channel, 3, padding=1),
            nn.BatchNorm1d(med_channel),
            nn.ReLU(),
            nn.Conv1d(med_channel, out_channel, 1),
            nn.BatchNorm1d(out_channel),
            nn.ReLU(),
        )
        self.res_layer = nn.Conv1d(in_channel, out_channel, 1, stride) if in_channel != out_channel else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.res_layer(x) if self.res_layer is not None else x
        return self.layer(x) + residual


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.att = nn.MultiheadAttention(embed_dim, num_heads)
        self.ffn = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim))
        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.layernorm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        att_output, _ = self.att(x, x, x)
        out1 = self.layernorm1(x + self.dropout1(att_output))
        ffn_output = self.ffn(out1)
        return self.layernorm2(out1 + self.dropout2(ffn_output))


class OfficialResNetTransformer(nn.Module):
    """Runnable form of the architecture in Cai et al.'s maincode.ipynb.

    The notebook defines ResNetTransformer with 1D ResNet bottlenecks followed by
    a multi-head attention block. This class keeps that architecture while
    removing notebook-global references such as x_train.shape.
    """

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, ff_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool1d(3, 2, 1),
            Bottleneck1D(64, 64, 256, False),
            Bottleneck1D(256, 64, 256, False),
            Bottleneck1D(256, 64, 256, False),
            Bottleneck1D(256, 128, 512, True),
            Bottleneck1D(512, 128, 512, False),
            Bottleneck1D(512, 128, 512, False),
            Bottleneck1D(512, 128, 512, False),
            nn.AdaptiveAvgPool1d(1),
        )
        self.transformer = TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
        self.classifier = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x.reshape(-1, 1, x.shape[1]))
        x = x.view(-1, 512).unsqueeze(0)
        x = self.transformer(x).squeeze(0)
        return self.classifier(x)


def _chemsys(formula: str | None) -> str:
    try:
        return "-".join(sorted(str(el) for el in Composition(str(formula)).elements))
    except Exception:
        return ""


TARGET_DERIVED_LEAKAGE_FIELDS = ("capacity_grav", "energy_grav")


def _official_feature_frame(
    df: pd.DataFrame,
    seed: int,
    drop_target_derived_fields: bool = False,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    torch.manual_seed(seed)
    out = df.copy()
    out["formula_charge_encoded"] = out["formula_charge"].apply(lambda x: ENCODE_FORMULA(x).tolist())
    out["formula_discharge_encoded"] = out["formula_discharge"].apply(lambda x: ENCODE_FORMULA(x).tolist())
    charge = pd.DataFrame(out["formula_charge_encoded"].tolist(), columns=[f"charge_formula_{i + 1}" for i in range(118)])
    discharge = pd.DataFrame(out["formula_discharge_encoded"].tolist(), columns=[f"discharge_formula_{i + 1}" for i in range(118)])
    out = pd.concat([out, charge, discharge], axis=1)

    embedding = nn.Embedding(230, 10)
    charge_tensor = torch.tensor(out["charge_space_group_number"].astype(int).clip(1, 230).values - 1)
    discharge_tensor = torch.tensor(out["discharge_space_group_number"].astype(int).clip(1, 230).values - 1)
    charge_emb = pd.DataFrame(embedding(charge_tensor).detach().numpy(), columns=[f"charge_embedding_{i}" for i in range(10)])
    discharge_emb = pd.DataFrame(embedding(discharge_tensor).detach().numpy(), columns=[f"discharge_embedding_{i}" for i in range(10)])
    out = pd.concat([out, charge_emb, discharge_emb], axis=1)
    out = pd.concat(
        [
            out,
            pd.get_dummies(out["working_ion"], prefix="working_ion"),
            pd.get_dummies(out["num_steps"], prefix="num_steps"),
            pd.get_dummies(out["charge_crystal_system"], prefix="charge_crystal_system"),
            pd.get_dummies(out["discharge_crystal_system"], prefix="discharge_crystal_system"),
        ],
        axis=1,
    )

    drop_cols = [
        "battery_id",
        "battery_formula",
        "framework_formula",
        "adj_pairs",
        "capacity_vol",
        "energy_vol",
        "formula_charge",
        "formula_discharge",
        "formula_charge_encoded",
        "formula_discharge_encoded",
        "id_charge",
        "id_discharge",
        "working_ion",
        "num_steps",
        "stability_charge",
        "stability_discharge",
        "charge_crystal_system",
        "discharge_crystal_system",
    ]
    y = out["average_voltage"].astype(float)
    leakage_drop_cols = [col for col in TARGET_DERIVED_LEAKAGE_FIELDS if col in out.columns] if drop_target_derived_fields else []
    x = out.drop(columns=drop_cols + ["average_voltage"] + leakage_drop_cols, errors="ignore")
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return x, y, leakage_drop_cols


def _target_derived_leakage_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {
        "formula": "average_voltage ~= energy_grav / capacity_grav",
        "fields": list(TARGET_DERIVED_LEAKAGE_FIELDS),
        "fields_present": {col: col in df.columns for col in TARGET_DERIVED_LEAKAGE_FIELDS},
    }
    required = {"average_voltage", "capacity_grav", "energy_grav"}
    if not required.issubset(df.columns):
        diagnostics["available"] = False
        diagnostics["reason"] = f"missing columns: {sorted(required - set(df.columns))}"
        return diagnostics
    cap = pd.to_numeric(df["capacity_grav"], errors="coerce").to_numpy(dtype=float)
    energy = pd.to_numeric(df["energy_grav"], errors="coerce").to_numpy(dtype=float)
    voltage = pd.to_numeric(df["average_voltage"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(cap) & np.isfinite(energy) & np.isfinite(voltage) & (np.abs(cap) > 1e-12)
    pred = np.full_like(voltage, np.nan, dtype=float)
    pred[valid] = energy[valid] / cap[valid]
    err = pred[valid] - voltage[valid]
    diagnostics.update(
        {
            "available": True,
            "n_total": int(len(df)),
            "n_valid": int(valid.sum()),
            "mae": float(np.mean(np.abs(err))) if err.size else None,
            "rmse": float(np.sqrt(np.mean(err**2))) if err.size else None,
            "max_abs_error": float(np.max(np.abs(err))) if err.size else None,
            "r2": float(r2_score(voltage[valid], pred[valid])) if int(valid.sum()) >= 2 else None,
        }
    )
    return diagnostics


def _leakage_diagnostics(raw_df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, seed: int) -> dict[str, Any]:
    train = raw_df.iloc[train_idx].copy()
    test = raw_df.iloc[test_idx].copy()
    train_chemsys = set(train["framework_formula"].map(_chemsys))
    diagnostics = {
        "seed": seed,
        "train_size": int(len(train)),
        "test_size": int(len(test)),
    }
    columns = ["formula_charge", "formula_discharge", "framework_formula", "working_ion", "id_charge", "id_discharge"]
    for col in columns:
        if col in raw_df.columns:
            train_values = set(train[col].astype(str))
            diagnostics[f"same_{col}_rate"] = float(test[col].astype(str).isin(train_values).mean())
    diagnostics["same_chemsys_rate"] = float(test["framework_formula"].map(_chemsys).isin(train_chemsys).mean())
    return diagnostics


def _train_and_eval(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, args: argparse.Namespace) -> dict[str, float]:
    model = OfficialResNetTransformer().to(args.device)
    train_dataset = TensorDataset(torch.FloatTensor(x_train).to(args.device), torch.FloatTensor(y_train[:, None]).to(args.device))
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    best = {"epoch": 0, "mae": float("inf"), "rmse": float("inf"), "r2": float("-inf")}
    final = {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    eval_interval = max(1, int(args.eval_interval))
    for _epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * int(batch_x.shape[0])
            total_count += int(batch_x.shape[0])
        interval = max(0, int(args.progress_log_interval))
        should_eval = _epoch == 1 or _epoch % eval_interval == 0 or _epoch == args.epochs
        if should_eval:
            model.eval()
            with torch.no_grad():
                pred = model(torch.FloatTensor(x_test).to(args.device)).detach().cpu().numpy().reshape(-1)
            final = {
                "mae": float(mean_absolute_error(y_test, pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
                "r2": float(r2_score(y_test, pred)),
            }
            if final["mae"] < best["mae"]:
                best = {"epoch": int(_epoch), **final}
        if interval and should_eval and (_epoch == 1 or _epoch % interval == 0 or _epoch == args.epochs):
            _status(
                {
                    "stage": "cai_reproduction_epoch",
                    "epoch": int(_epoch),
                    "epochs": int(args.epochs),
                    "train_loss": total_loss / max(1, total_count),
                    "test_mae": final["mae"],
                    "test_rmse": final["rmse"],
                    "best_test_mae": best["mae"],
                    "best_test_epoch": best["epoch"],
                }
            )
    model.eval()
    with torch.no_grad():
        pred = model(torch.FloatTensor(x_test).to(args.device)).detach().cpu().numpy().reshape(-1)
    final = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
    }
    if final["mae"] < best["mae"]:
        best = {"epoch": int(args.epochs), **final}
    if args.reporting_mode == "best_observed":
        return {
            "mae": best["mae"],
            "rmse": best["rmse"],
            "r2": best["r2"],
            "reported_epoch": best["epoch"],
            "final_mae": final["mae"],
            "final_rmse": final["rmse"],
            "final_r2": final["r2"],
            "best_observed_test_mae": best["mae"],
            "best_observed_test_rmse": best["rmse"],
            "best_observed_test_r2": best["r2"],
            "reporting_mode": "best_observed",
        }
    return {
        "mae": final["mae"],
        "rmse": final["rmse"],
        "r2": final["r2"],
        "reported_epoch": int(args.epochs),
        "final_mae": final["mae"],
        "final_rmse": final["rmse"],
        "final_r2": final["r2"],
        "best_observed_test_mae": best["mae"],
        "best_observed_test_rmse": best["rmse"],
        "best_observed_test_r2": best["r2"],
        "best_observed_test_epoch": best["epoch"],
        "reporting_mode": "final_epoch",
    }


def _parse_seed_pairs(value: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            split_seed, torch_seed = item.split(":", 1)
            pairs.append((int(split_seed), int(torch_seed)))
        else:
            seed = int(item)
            pairs.append((seed, seed))
    return pairs


def _summarize(rows: list[dict[str, Any]], repo_dir: Path | None) -> dict[str, Any]:
    return {
        "repo_dir": str(repo_dir) if repo_dir else None,
        "protocol": "Cai et al. official-data random 90/10 split reproduction",
        "n_seeds": len(rows),
        "mae_mean": mean(float(row["mae"]) for row in rows),
        "mae_std": stdev(float(row["mae"]) for row in rows) if len(rows) > 1 else 0.0,
        "rmse_mean": mean(float(row["rmse"]) for row in rows),
        "rmse_std": stdev(float(row["rmse"]) for row in rows) if len(rows) > 1 else 0.0,
        "r2_mean": mean(float(row["r2"]) for row in rows),
        "r2_std": stdev(float(row["r2"]) for row in rows) if len(rows) > 1 else 0.0,
        "note": "Do not mix this original-data random-split result with PBERA strict-split results as a fair comparison.",
    }


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, remaining = pre.parse_known_args()
    config: dict[str, Any] = {}
    if pre_args.config is not None:
        with pre_args.config.open(encoding="utf-8") as handle:
            config = json.load(handle)

    parser = argparse.ArgumentParser(
        description="Faithfully reproduce Cai et al. official-data random 90/10 MHA-ResNet runs.",
        parents=[pre],
    )
    parser.add_argument("--repo-dir", type=Path, default=Path("external/cai_mha_resnet"))
    parser.add_argument("--data-csv", type=Path, default=None)
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional externally recorded metrics list; bypasses training.")
    parser.add_argument(
        "--seeds",
        type=str,
        default="1,2,3",
        help="Comma-separated seeds. Use S:T to separate split seed S and torch/model seed T.",
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--train-size", type=float, default=0.9003)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/descriptor_baselines/cai_reproduction_random_split"))
    parser.add_argument("--progress-log-interval", type=int, default=10, help="Print JSON status every N epochs; 0 disables status logs.")
    parser.add_argument("--eval-interval", type=int, default=1, help="Evaluate test set every N epochs for best-observed reporting.")
    parser.add_argument("--reporting-mode", choices=["final_epoch", "best_observed"], default="best_observed")
    parser.add_argument(
        "--drop-target-derived-fields",
        action="store_true",
        help=(
            "Remove capacity_grav and energy_grav from Cai official tabular inputs. "
            "These two fields reconstruct average_voltage as energy_grav / capacity_grav and otherwise leak the target."
        ),
    )
    parser.set_defaults(**config)
    args = parser.parse_args(remaining)
    args.config = pre_args.config

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pca_rows: list[dict[str, Any]] = []
    if args.metrics_json is not None:
        rows = json.load(args.metrics_json.open(encoding="utf-8"))
        diagnostics: list[dict[str, Any]] = []
    else:
        data_csv = args.data_csv or args.repo_dir / "Data" / "data.csv"
        raw_df = pd.read_csv(data_csv)
        target_leakage_diagnostics = _target_derived_leakage_diagnostics(raw_df)
        rows = []
        diagnostics = []
        for split_seed, torch_seed in _parse_seed_pairs(args.seeds):
            _status(
                {
                    "stage": "cai_reproduction_seed_start",
                    "split_seed": split_seed,
                    "torch_seed": torch_seed,
                    "epochs": int(args.epochs),
                }
            )
            torch.manual_seed(torch_seed)
            np.random.seed(split_seed)
            x_df, y, removed_target_derived_fields = _official_feature_frame(
                raw_df,
                seed=torch_seed,
                drop_target_derived_fields=args.drop_target_derived_fields,
            )
            indices = np.arange(len(raw_df))
            train_idx, test_idx = train_test_split(indices, train_size=args.train_size, random_state=split_seed)
            pca = PCA(0.99)
            x_train_pca = pca.fit_transform(x_df.iloc[train_idx])
            x_test_pca = pca.transform(x_df.iloc[test_idx])
            scaler = preprocessing.MinMaxScaler()
            x_train = scaler.fit_transform(x_train_pca)
            x_test = scaler.transform(x_test_pca)
            _status(
                {
                    "stage": "cai_reproduction_features_ready",
                    "split_seed": split_seed,
                    "torch_seed": torch_seed,
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "raw_feature_dim": int(x_df.shape[1]),
                    "pca_components": int(pca.n_components_),
                    "drop_target_derived_fields": bool(args.drop_target_derived_fields),
                    "removed_target_derived_fields": removed_target_derived_fields,
                }
            )
            result = _train_and_eval(x_train, y.iloc[train_idx].values.astype(float), x_test, y.iloc[test_idx].values.astype(float), args)
            result.update(
                {
                    "seed": split_seed,
                    "split_seed": split_seed,
                    "torch_seed": torch_seed,
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "pca_components": int(x_train.shape[1]),
                    "drop_target_derived_fields": bool(args.drop_target_derived_fields),
                    "removed_target_derived_fields": removed_target_derived_fields,
                }
            )
            rows.append(result)
            diagnostics.append(_leakage_diagnostics(raw_df, train_idx, test_idx, split_seed) | {"torch_seed": torch_seed})
            _status({"stage": "cai_reproduction_seed_done", **result})
            pca_rows.append(
                {
                    "protocol": "Cai official-data random 90/10 reproduction",
                    "seed": split_seed,
                    "split_seed": split_seed,
                    "torch_seed": torch_seed,
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "raw_feature_dim": int(x_df.shape[1]),
                    "pca_variance_target": 0.99,
                    "pca_components": int(pca.n_components_),
                    "pca_explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
                    "fit_scope": "train_split_only",
                    "test_participates_in_fit": False,
                    "drop_target_derived_fields": bool(args.drop_target_derived_fields),
                    "removed_target_derived_fields": ",".join(removed_target_derived_fields),
                }
            )
    if args.metrics_json is not None:
        target_leakage_diagnostics = {}

    summary = _summarize(rows, args.repo_dir)
    summary["drop_target_derived_fields"] = bool(args.drop_target_derived_fields)
    summary["target_derived_fields"] = list(TARGET_DERIVED_LEAKAGE_FIELDS)
    summary["target_derived_leakage_diagnostics"] = target_leakage_diagnostics
    with (args.out_dir / "cai_reproduction_random_split.json").open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "per_seed": rows}, handle, ensure_ascii=False, indent=2)
    with (args.out_dir / "target_derived_leakage_diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(target_leakage_diagnostics, handle, ensure_ascii=False, indent=2)
    with (args.out_dir / "random_split_leakage_diagnostics.json").open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, ensure_ascii=False, indent=2)
    with (args.out_dir / "pca_dim_per_fold.json").open("w", encoding="utf-8") as handle:
        json.dump(pca_rows, handle, ensure_ascii=False, indent=2)
    _write_csv(args.out_dir / "cai_reproduction_random_split.csv", [summary])
    _write_csv(args.out_dir / "cai_reproduction_random_split_per_seed.csv", rows)
    _write_csv(args.out_dir / "random_split_leakage_diagnostics.csv", diagnostics)
    _write_csv(args.out_dir / "pca_dim_per_fold.csv", pca_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

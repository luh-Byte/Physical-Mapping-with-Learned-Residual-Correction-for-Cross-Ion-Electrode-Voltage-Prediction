from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from battery_crystalformer.ion_features import working_ion_features  # noqa: E402
from battery_crystalformer.screening.models import load_pair_model  # noqa: E402
from battery_crystalformer.train_single_task import load_embedding_map  # noqa: E402


BACKBONE_MAP = {
    "crystalformer": "crystalformer",
    "crystal": "crystalformer",
    "chgnet": "chgnet",
    "alignn": "alignn",
    "m3gnet": "m3gnet",
    "matgl": "m3gnet",
}

DISPLAY_BACKBONE = {
    "crystalformer": "Crystalformer",
    "chgnet": "CHGNet",
    "alignn": "ALIGNN",
    "m3gnet": "M3GNet",
}

SPLIT_MAP = {
    "GF": ("group_formula", "group_formula_5fold"),
    "ED": ("endpoint_disjoint", "endpoint_disjoint_5fold"),
    "FW": ("framework_disjoint", "framework_disjoint_5fold"),
    "CS": ("chemsys_disjoint", "chemsys_disjoint_5fold"),
    "LOIO": ("leave_one_ion_out", "leave_one_ion_out"),
}

PAPER_COLORS = [
    "#0000FF7A",
    "#47EAED",
    "#F264A6",
    "#6CF572",
    "#BDFA2D",
    "#F5DC4F",
    "#FF4A4A",
    "#FF714A",
    "#A21CDB",
    "#FAADFF",
]

OCCLUSION_GROUPS = [
    "charge_endpoint",
    "discharge_endpoint",
    "signed_difference",
    "absolute_difference",
    "elementwise_product",
    "working_ion",
    "cross_attention",
    "learned_relation_tokens",
    "dual_pair_branch",
]


@dataclass
class RunResult:
    aligned: pd.DataFrame
    skipped: list[dict[str, str]]


def apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.labelcolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def canonical_backbone(name: str) -> str:
    key = name.lower()
    if key not in BACKBONE_MAP:
        raise ValueError(f"Unknown backbone: {name}")
    return BACKBONE_MAP[key]


def canonical_split(name: str) -> tuple[str, str]:
    key = name.upper()
    if key not in SPLIT_MAP:
        raise ValueError(f"Unknown split: {name}")
    return SPLIT_MAP[key]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_source_index"] = idx
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_table(path: Path, rows: list[dict[str, Any]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text(f"# {title}\n\nNo rows generated.\n", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    lines = [f"# {title}", "", "| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(format_value(row.get(field)) for field in fields) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return "" if value is None else str(value)


def safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return math.nan
    if np.nanstd(x[mask]) <= 1e-12 or np.nanstd(y[mask]) <= 1e-12:
        return math.nan
    return float(pearsonr(x[mask], y[mask]).statistic if kind == "pearson" else spearmanr(x[mask], y[mask]).statistic)


def residual_r2(residual_true: np.ndarray, residual_pred: np.ndarray) -> float:
    mask = np.isfinite(residual_true) & np.isfinite(residual_pred)
    if int(mask.sum()) < 2:
        return math.nan
    denom = float(np.var(residual_true[mask]))
    if denom <= 1e-12:
        return math.nan
    return float(1.0 - np.var(residual_true[mask] - residual_pred[mask]) / denom)


def regression_row(df: pd.DataFrame, group: dict[str, Any]) -> dict[str, Any]:
    rt = df["residual_true"].to_numpy(float)
    rp = df["residual_pred"].to_numpy(float)
    he = df["hybrid_error"].to_numpy(float)
    trace = {
        "fold_id": group.pop("fold_id", "all"),
        "pair_id": group.pop("pair_id", "multiple"),
    }
    return {
        **group,
        **trace,
        "n_samples": int(len(df)),
        "mean_residual_true": float(np.mean(rt)),
        "std_residual_true": float(np.std(rt, ddof=1)) if len(rt) > 1 else 0.0,
        "mae_residual_true": float(np.mean(np.abs(rt))),
        "mean_hybrid_error": float(np.mean(he)),
        "std_hybrid_error": float(np.std(he, ddof=1)) if len(he) > 1 else 0.0,
        "mae_hybrid_error": float(np.mean(np.abs(he))),
        "pearson_residual_corr": safe_corr(rt, rp, "pearson"),
        "spearman_residual_corr": safe_corr(rt, rp, "spearman"),
        "residual_r2": residual_r2(rt, rp),
    }


def build_aligned_from_screening(backbone: str, split_name: str, split_short: str) -> pd.DataFrame | None:
    if split_name == "endpoint_disjoint":
        path = ROOT / "outputs" / "screening_voltage_decision" / f"{backbone}_endpoint_disjoint" / "voltage_predictions.csv"
    elif split_name == "leave_one_ion_out":
        path = ROOT / "outputs" / "screening_voltage_decision" / f"{backbone}_leave_one_ion" / "voltage_predictions.csv"
    else:
        return None
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return normalize_prediction_frame(df, backbone, split_name, split_short, source=str(path))


def build_aligned_from_residual_run(backbone: str, split_name: str, split_dir: str, split_short: str) -> pd.DataFrame | None:
    base = ROOT / "runs" / backbone / "residual_correction" / split_dir / "average_voltage"
    files = sorted(base.glob(f"{split_name}_fold*/val_predictions.csv"))
    if not files:
        return None
    frames = []
    for path in files:
        df = pd.read_csv(path)
        fold_match = re.search(r"_fold(\d+)", str(path))
        df["fold"] = int(fold_match.group(1)) if fold_match else -1
        if split_name == "leave_one_ion_out":
            ions = sorted(df["working_ion"].dropna().astype(str).unique().tolist())
            df["heldout_ion"] = ions[0] if len(ions) == 1 else ",".join(ions)
        else:
            df["heldout_ion"] = ""
        frames.append(df)
    return normalize_prediction_frame(pd.concat(frames, ignore_index=True), backbone, split_name, split_short, source=str(base))


def normalize_prediction_frame(df: pd.DataFrame, backbone: str, split_name: str, split_short: str, source: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["pair_id"] = df["pair_id"].astype(str)
    out["fold_id"] = df.get("fold", pd.Series([-1] * len(df))).astype(int)
    out["split"] = split_short
    out["split_name"] = split_name
    out["backbone"] = DISPLAY_BACKBONE[backbone]
    out["working_ion"] = df["working_ion"].astype(str)
    out["heldout_ion"] = df.get("heldout_ion", pd.Series([""] * len(df))).fillna("").astype(str)
    out["V_true"] = first_present(df, ["v_true", "average_voltage_true"]).astype(float)
    out["V_formula"] = first_present(df, ["v_formula", "formula_voltage"]).astype(float)
    out["V_hybrid"] = first_present(df, ["v_hybrid", "hybrid_voltage"]).astype(float)
    out["residual_true"] = out["V_true"] - out["V_formula"]
    out["residual_pred"] = out["V_hybrid"] - out["V_formula"]
    out["hybrid_error"] = out["V_true"] - out["V_hybrid"]
    out["formula_error"] = out["V_true"] - out["V_formula"]
    out["source_file"] = source
    return out.replace([np.inf, -np.inf], np.nan).dropna(subset=["V_true", "V_formula", "V_hybrid"])


def first_present(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    for col in columns:
        if col in df.columns:
            return df[col]
    raise KeyError(f"None of columns exist: {columns}")


def collect_aligned_predictions(backbones: list[str], splits: list[str]) -> RunResult:
    frames = []
    skipped: list[dict[str, str]] = []
    for backbone in backbones:
        for split_short in splits:
            split_name, split_dir = canonical_split(split_short)
            df = build_aligned_from_screening(backbone, split_name, split_short)
            if df is None:
                df = build_aligned_from_residual_run(backbone, split_name, split_dir, split_short)
            if df is None or df.empty:
                skipped.append({"task": "learnability", "backbone": DISPLAY_BACKBONE[backbone], "split": split_short, "reason": "no reusable prediction output found"})
                continue
            frames.append(df)
    aligned = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return RunResult(aligned=aligned, skipped=skipped)


def learnability(aligned: pd.DataFrame, out_dir: Path, fig_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if aligned.empty:
        return [], []
    per_fold = [
        regression_row(group, {"backbone": backbone, "split": split, "fold_id": int(fold), "pair_id": "multiple"})
        for (backbone, split, fold), group in aligned.groupby(["backbone", "split", "fold_id"], sort=True)
    ]
    summary = [
        regression_row(group, {"backbone": backbone, "split": split, "fold_id": "all", "pair_id": "multiple"})
        for (backbone, split), group in aligned.groupby(["backbone", "split"], sort=True)
    ]
    write_csv(out_dir / "residual_learnability_per_fold.csv", per_fold)
    write_csv(out_dir / "residual_learnability_summary.csv", summary)
    write_markdown_table(out_dir / "residual_learnability_summary.md", summary, "Residual Learnability Summary")
    aligned.to_parquet(out_dir / "residual_predictions_aligned.parquet", index=False)

    for (backbone, split), group in aligned.groupby(["backbone", "split"], sort=True):
        if split not in {"ED", "LOIO"}:
            continue
        plot_residual_scatter(group, fig_dir / f"residual_scatter_{slug(backbone)}_{split.lower()}")
    return summary, per_fold


def plot_residual_scatter(df: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), constrained_layout=True)
    ions = sorted(df["working_ion"].unique().tolist())
    color_map = {ion: PAPER_COLORS[i % len(PAPER_COLORS)] for i, ion in enumerate(ions)}
    for ion, group in df.groupby("working_ion"):
        ax.scatter(group["residual_true"], group["residual_pred"], s=12, alpha=0.68, color=color_map[ion], label=ion, edgecolors="none")
    low = float(np.nanmin([df["residual_true"].min(), df["residual_pred"].min()]))
    high = float(np.nanmax([df["residual_true"].max(), df["residual_pred"].max()]))
    ax.plot([low, high], [low, high], color="black", linewidth=1.0, linestyle="--")
    pearson = safe_corr(df["residual_true"].to_numpy(float), df["residual_pred"].to_numpy(float), "pearson")
    spearman = safe_corr(df["residual_true"].to_numpy(float), df["residual_pred"].to_numpy(float), "spearman")
    r2 = residual_r2(df["residual_true"].to_numpy(float), df["residual_pred"].to_numpy(float))
    ax.text(0.04, 0.96, f"Pearson = {pearson:.3f}\nSpearman = {spearman:.3f}\nResidual R2 = {r2:.3f}", transform=ax.transAxes, va="top", ha="left")
    ax.set_xlabel("residual_true = V_true - V_formula")
    ax.set_ylabel("residual_pred = V_hybrid - V_formula")
    ax.set_title(f"{df['backbone'].iloc[0]} {df['split'].iloc[0]} residual learnability")
    ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def per_ion_decomposition(aligned: pd.DataFrame, out_dir: Path, fig_dir: Path) -> list[dict[str, Any]]:
    loio = aligned[aligned["split"] == "LOIO"].copy()
    if loio.empty:
        return []
    rows = []
    for (backbone, heldout_ion), group in loio.groupby(["backbone", "heldout_ion"], sort=True):
        formula_err = group["V_formula"].to_numpy(float) - group["V_true"].to_numpy(float)
        hybrid_err = group["V_hybrid"].to_numpy(float) - group["V_true"].to_numpy(float)
        formula_mae = float(np.mean(np.abs(formula_err)))
        pbera_mae = float(np.mean(np.abs(hybrid_err)))
        improvement = formula_mae - pbera_mae
        rows.append(
            {
                "backbone": backbone,
                "split": "LOIO",
                "fold_id": ",".join(map(str, sorted(group["fold_id"].unique().tolist()))),
                "pair_id": "multiple",
                "heldout_ion": heldout_ion,
                "n_samples": int(len(group)),
                "formula_MAE": formula_mae,
                "PBERA_MAE": pbera_mae,
                "absolute_improvement": improvement,
                "relative_improvement": improvement / formula_mae if formula_mae > 0 else math.nan,
                "mean_residual_true": float(group["residual_true"].mean()),
                "std_residual_true": float(group["residual_true"].std(ddof=1)),
                "mean_residual_pred": float(group["residual_pred"].mean()),
                "std_residual_pred": float(group["residual_pred"].std(ddof=1)),
                "mean_hybrid_error": float((group["V_true"] - group["V_hybrid"]).mean()),
                "std_hybrid_error": float((group["V_true"] - group["V_hybrid"]).std(ddof=1)),
                "bias_formula": float(formula_err.mean()),
                "bias_hybrid": float(hybrid_err.mean()),
            }
        )
    write_csv(out_dir / "per_ion_residual_decomposition.csv", rows)
    write_markdown_table(out_dir / "per_ion_residual_decomposition.md", rows, "LOIO Per-Ion Residual Decomposition")

    decomp = pd.DataFrame(rows)
    for backbone, group in loio.groupby("backbone", sort=True):
        plot_per_ion_distribution(group, fig_dir / f"per_ion_residual_distribution_{slug(backbone)}")
        plot_improvement_vs_formula_error(decomp[decomp["backbone"] == backbone], fig_dir / f"per_ion_improvement_vs_formula_error_{slug(backbone)}")
    plot_all_backbone_improvement(decomp, fig_dir / "loio_residual_decomposition_all_backbones")
    return rows


def ion_order(values: list[str]) -> list[str]:
    preferred = ["Li", "Mg", "Ca", "Na", "Zn", "K", "Y", "Al", "Rb", "Cs"]
    return [ion for ion in preferred if ion in values] + [ion for ion in sorted(values) if ion not in preferred]


def plot_per_ion_distribution(df: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    ions = ion_order(df["heldout_ion"].unique().tolist())
    data = [df[df["heldout_ion"] == ion]["residual_true"].to_numpy(float) for ion in ions]
    fig, ax = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    bp = ax.boxplot(data, tick_labels=ions, patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PAPER_COLORS[i % len(PAPER_COLORS)])
        patch.set_edgecolor("black")
        patch.set_alpha(0.75)
    means = [float(np.mean(x)) for x in data]
    ax.scatter(range(1, len(ions) + 1), means, color="black", s=18, marker="D", zorder=3, label="Mean")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Held-out working ion")
    ax.set_ylabel("residual_true = V_true - V_formula")
    ax.set_title(f"{df['backbone'].iloc[0]} LOIO residual distribution")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_improvement_vs_formula_error(df: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.8), constrained_layout=True)
    sizes = 30 + 220 * df["n_samples"] / max(float(df["n_samples"].max()), 1.0)
    ax.scatter(df["formula_MAE"], df["absolute_improvement"], s=sizes, color=PAPER_COLORS[0], alpha=0.75, edgecolor="black", linewidth=0.6)
    for _, row in df.iterrows():
        ax.text(row["formula_MAE"], row["absolute_improvement"], str(row["heldout_ion"]), fontsize=8, ha="center", va="center")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("formula_MAE")
    ax.set_ylabel("absolute_improvement")
    ax.set_title(f"{df['backbone'].iloc[0]} LOIO improvement vs formula error")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all_backbone_improvement(df: pd.DataFrame, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    ions = ion_order(df["heldout_ion"].unique().tolist())
    backbones = sorted(df["backbone"].unique().tolist())
    x = np.arange(len(ions))
    width = 0.8 / max(len(backbones), 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    for i, backbone in enumerate(backbones):
        vals = []
        for ion in ions:
            sub = df[(df["backbone"] == backbone) & (df["heldout_ion"] == ion)]
            vals.append(float(sub["absolute_improvement"].iloc[0]) if not sub.empty else np.nan)
        ax.bar(x + (i - (len(backbones) - 1) / 2) * width, vals, width=width, color=PAPER_COLORS[i % len(PAPER_COLORS)], edgecolor="black", linewidth=0.5, label=backbone)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, ions)
    ax.set_xlabel("Held-out ion")
    ax.set_ylabel("absolute_improvement")
    ax.set_title("LOIO residual decomposition across backbones")
    ax.legend(frameon=False, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_occlusion(backbones: list[str], splits: list[str], out_dir: Path, fig_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame, list[dict[str, str]]]:
    per_fold: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    allowed = {"crystalformer", "chgnet"}
    for backbone in backbones:
        if backbone not in allowed:
            skipped.append({"task": "occlusion", "backbone": DISPLAY_BACKBONE[backbone], "split": "*", "reason": "occlusion limited to Crystalformer and CHGNet in this pass"})
            continue
        for split_short in splits:
            if split_short not in {"ED", "LOIO"}:
                skipped.append({"task": "occlusion", "backbone": DISPLAY_BACKBONE[backbone], "split": split_short, "reason": "occlusion prioritized for ED and LOIO only"})
                continue
            split_name, _ = canonical_split(split_short)
            run_name = f"{backbone}_{'endpoint_disjoint' if split_short == 'ED' else 'leave_one_ion'}"
            meta_path = ROOT / "outputs" / "screening_voltage_decision" / run_name / "metadata.json"
            pred_path = ROOT / "outputs" / "screening_voltage_decision" / run_name / "voltage_predictions.csv"
            if not meta_path.exists() or not pred_path.exists():
                skipped.append({"task": "occlusion", "backbone": DISPLAY_BACKBONE[backbone], "split": split_short, "reason": "metadata or voltage_predictions missing"})
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            args = meta["args"]
            embeddings = load_embedding_map(ROOT / args["embeddings"])
            emb_dim = int(next(iter(embeddings.values())).shape[0])
            pred_df = pd.read_csv(pred_path)
            for ck in meta["metadata"].get("checkpoints", []):
                checkpoint = ROOT / ck["pbera_checkpoint"]
                if not checkpoint.exists():
                    skipped.append({"task": "occlusion", "backbone": DISPLAY_BACKBONE[backbone], "split": split_short, "reason": f"missing checkpoint {checkpoint}"})
                    continue
                fold_rows = pred_df[pred_df["fold"] == int(ck["fold"])].copy()
                if fold_rows.empty:
                    continue
                model, scaler = load_pair_model(checkpoint, emb_dim, "cpu", scaler_key="residual_scaler")
                baseline_resid = (fold_rows["v_hybrid"] - fold_rows["v_formula"]).to_numpy(float)
                baseline_mae = float(np.mean(np.abs(fold_rows["v_true"].to_numpy(float) - fold_rows["v_hybrid"].to_numpy(float))))
                for group in OCCLUSION_GROUPS:
                    pred_resid = predict_occluded_residuals(model, scaler, fold_rows, embeddings, group)
                    v_hybrid_occ = fold_rows["v_formula"].to_numpy(float) + pred_resid
                    occ_mae = float(np.mean(np.abs(fold_rows["v_true"].to_numpy(float) - v_hybrid_occ)))
                    changes = np.abs(pred_resid - baseline_resid)
                    corr = safe_corr(pred_resid, baseline_resid, "pearson")
                    rec = {
                        "backbone": DISPLAY_BACKBONE[backbone],
                        "split": split_short,
                        "fold_id": int(ck["fold"]),
                        "pair_id": "multiple",
                        "occlusion_group": group,
                        "n_samples": int(len(fold_rows)),
                        "baseline_PBERA_MAE": baseline_mae,
                        "occluded_PBERA_MAE": occ_mae,
                        "delta_MAE": occ_mae - baseline_mae,
                        "mean_abs_prediction_change": float(np.mean(changes)),
                        "median_abs_prediction_change": float(np.median(changes)),
                        "corr_residual_pred_occluded_vs_baseline": corr,
                    }
                    per_fold.append(rec)
                    for pair_id, ion, base, occ in zip(fold_rows["pair_id"], fold_rows["working_ion"], baseline_resid, pred_resid):
                        predictions.append(
                            {
                                "backbone": DISPLAY_BACKBONE[backbone],
                                "split": split_short,
                                "fold_id": int(ck["fold"]),
                                "pair_id": pair_id,
                                "working_ion": ion,
                                "occlusion_group": group,
                                "residual_pred": float(base),
                                "residual_pred_occluded": float(occ),
                                "abs_prediction_change": float(abs(occ - base)),
                            }
                        )
    summary = summarize_occlusion(per_fold)
    write_csv(out_dir / "token_occlusion_per_fold.csv", per_fold)
    write_csv(out_dir / "token_occlusion_summary.csv", summary)
    write_markdown_table(out_dir / "token_occlusion_summary.md", summary, "Token Occlusion Summary")
    pred_df = pd.DataFrame(predictions)
    if not pred_df.empty:
        pred_df.to_parquet(out_dir / "token_occlusion_predictions.parquet", index=False)
    write_occlusion_notes(out_dir / "token_occlusion_notes.md", skipped)
    summary_df = pd.DataFrame(summary)
    if not summary_df.empty:
        for (backbone, split), group in summary_df.groupby(["backbone", "split"]):
            plot_occlusion_bar(group, "delta_MAE_mean", "delta_MAE", fig_dir / f"token_occlusion_delta_mae_{slug(backbone)}_{split.lower()}")
            plot_occlusion_bar(group, "mean_abs_prediction_change_mean", "mean_abs_prediction_change", fig_dir / f"token_occlusion_prediction_change_{slug(backbone)}_{split.lower()}")
    return summary, per_fold, pred_df, skipped


def predict_occluded_residuals(model: torch.nn.Module, scaler: Any, rows: pd.DataFrame, embeddings: dict[str, np.ndarray], group: str) -> np.ndarray:
    out = []
    batch_size = 512
    for start in range(0, len(rows), batch_size):
        chunk = rows.iloc[start : start + batch_size]
        charged = torch.tensor(np.stack([embeddings[str(v)] for v in chunk["charge_endpoint_id"]]), dtype=torch.float32)
        discharged = torch.tensor(np.stack([embeddings[str(v)] for v in chunk["discharge_endpoint_id"]]), dtype=torch.float32)
        ion = torch.tensor(np.stack([working_ion_features(str(v)) for v in chunk["working_ion"]]), dtype=torch.float32)
        with torch.no_grad():
            pred = forward_with_occlusion(model, charged, discharged, ion, group)
        out.append(scaler.inverse_values(pred.detach().cpu().numpy()))
    return np.concatenate(out)


def forward_with_occlusion(model: torch.nn.Module, charged: torch.Tensor, discharged: torch.Tensor, ion_features: torch.Tensor, group: str) -> torch.Tensor:
    h_c = model.charge_adapter(model.charge_input_norm(charged))
    h_d = model.discharge_adapter(model.discharge_input_norm(discharged))
    if group == "charge_endpoint":
        h_c = torch.zeros_like(h_c)
    if group == "discharge_endpoint":
        h_d = torch.zeros_like(h_d)
    dis_to_ch = model.cross(h_d[:, None], h_c[:, None], h_c[:, None], need_weights=False)[0].squeeze(1)
    ch_to_dis = model.cross(h_c[:, None], h_d[:, None], h_d[:, None], need_weights=False)[0].squeeze(1)
    if group == "cross_attention":
        dis_to_ch = torch.zeros_like(dis_to_ch)
        ch_to_dis = torch.zeros_like(ch_to_dis)
    signed = h_d - h_c
    absolute = torch.abs(signed)
    product = h_d * h_c
    signed_token = torch.zeros_like(signed) if group == "signed_difference" else signed
    absolute_token = torch.zeros_like(absolute) if group == "absolute_difference" else absolute
    product_token = torch.zeros_like(product) if group == "elementwise_product" else product
    base_tokens = torch.stack([h_d, h_c, signed_token, absolute_token, product_token, dis_to_ch, ch_to_dis], dim=1)
    base_tokens = base_tokens + model.token_ff(model.token_norm(base_tokens))
    learned_input = torch.cat([h_d, h_c, signed_token, product_token], dim=-1)
    learned = model.learned_relation(learned_input)
    learned = learned.view(h_c.shape[0], model.learned_relation_token_count, h_c.shape[-1])
    if group == "learned_relation_tokens":
        learned = torch.zeros_like(learned)
    cls = model.cls.expand(h_c.shape[0], -1, -1)
    ion_token = model.ion_conditioner(ion_features)
    if group == "working_ion":
        ion_token = torch.zeros_like(ion_token)
    tokens = torch.cat([cls, base_tokens, learned, ion_token[:, None]], dim=1)
    related_tokens = model.relation(tokens)
    weights = torch.softmax(model.pool_score(related_tokens).squeeze(-1), dim=-1)
    pooled = torch.sum(related_tokens * weights[..., None], dim=1)
    out_parts = [related_tokens[:, 0], pooled, related_tokens[:, 1:].mean(dim=1)]
    pair_features = torch.cat([h_d, h_c, signed_token, absolute_token, product_token, dis_to_ch, ch_to_dis, ion_token], dim=-1)
    pair_out = model.pair_branch(pair_features)
    if group == "dual_pair_branch":
        pair_out = torch.zeros_like(pair_out)
    gate = model.pair_gate(torch.cat([out_parts[0], out_parts[1], out_parts[2], pair_out], dim=-1))
    out_parts.append(gate * pair_out)
    return model.regressor(torch.cat(out_parts, dim=-1)).squeeze(-1)


def summarize_occlusion(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out = []
    for keys, group in df.groupby(["backbone", "split", "occlusion_group"], sort=True):
        backbone, split, occ = keys
        out.append(
            {
                "backbone": backbone,
                "split": split,
                "fold_id": "all",
                "pair_id": "multiple",
                "occlusion_group": occ,
                "n_samples": int(group["n_samples"].sum()),
                "baseline_PBERA_MAE_mean": float(group["baseline_PBERA_MAE"].mean()),
                "occluded_PBERA_MAE_mean": float(group["occluded_PBERA_MAE"].mean()),
                "delta_MAE_mean": float(group["delta_MAE"].mean()),
                "delta_MAE_std": float(group["delta_MAE"].std(ddof=1)) if len(group) > 1 else 0.0,
                "mean_abs_prediction_change_mean": float(group["mean_abs_prediction_change"].mean()),
                "median_abs_prediction_change_mean": float(group["median_abs_prediction_change"].mean()),
                "corr_mean": float(group["corr_residual_pred_occluded_vs_baseline"].mean()),
            }
        )
    return out


def write_occlusion_notes(path: Path, skipped: list[dict[str, str]]) -> None:
    lines = [
        "# Token Occlusion Notes",
        "",
        "Occlusion is inference-only and uses the trained PBERA residual checkpoints. Groups are mapped to `PairRelationRegressor.forward` tensors:",
        "",
        "- `charge_endpoint`: zeroes adapted charged endpoint representation `h_c`.",
        "- `discharge_endpoint`: zeroes adapted discharged endpoint representation `h_d`.",
        "- `signed_difference`: zeroes `h_d - h_c` token and matching pair-branch feature block.",
        "- `absolute_difference`: zeroes `abs(h_d - h_c)` token and matching pair-branch feature block.",
        "- `elementwise_product`: zeroes `h_d * h_c` token and matching pair-branch feature block.",
        "- `working_ion`: zeroes the ion-conditioned token from `IonConditioner`.",
        "- `cross_attention`: zeroes `dis_to_ch` and `ch_to_dis` cross-attention outputs.",
        "- `learned_relation_tokens`: zeroes learned relation tokens after `learned_relation(...)`.",
        "- `dual_pair_branch`: zeroes the pair branch output before the gate contribution is appended.",
        "",
        "Skipped items:",
    ]
    for row in skipped:
        lines.append(f"- {row.get('task')}: {row.get('backbone')} {row.get('split')} - {row.get('reason')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_occlusion_bar(df: pd.DataFrame, value_col: str, ylabel: str, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.sort_values(value_col, ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    ax.bar(ordered["occlusion_group"], ordered[value_col], color=PAPER_COLORS[: len(ordered)], edgecolor="black", linewidth=0.6)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Occlusion group")
    ax.set_title(f"{ordered['backbone'].iloc[0]} {ordered['split'].iloc[0]} {ylabel}")
    ax.tick_params(axis="x", rotation=35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def energy_propagation(backbones: list[str], aligned: pd.DataFrame, data_rows: list[dict[str, Any]], out_dir: Path, fig_dir: Path) -> tuple[list[dict[str, Any]], pd.DataFrame, list[dict[str, str]]]:
    pair_meta = {row["pair_id"]: row for row in data_rows}
    total_refs = build_total_energy_reference(
        data_rows=data_rows,
        raw_path=ROOT / "data" / "raw" / "insertion_electrodes_raw.jsonl",
        out_path=ROOT / "data" / "eform" / "endpoint_total_energy_reference.csv",
    )
    pair_rows = []
    summary = []
    audit = []
    for backbone in backbones:
        display = DISPLAY_BACKBONE[backbone]
        pred_path = native_energy_path(backbone)
        energy_type = "total energy" if backbone == "chgnet" else "formation energy"
        if pred_path is None or not pred_path.exists():
            audit.append({"backbone": display, "energy_type": energy_type, "status": "skipped", "reason": "native energy prediction file missing"})
            continue
        pred = pd.read_csv(pred_path)
        rows = []
        for _, row in pred.iterrows():
            meta = pair_meta.get(str(row["pair_id"]))
            if meta is None:
                continue
            zdx = float(meta["ion_charge_z"]) * float(meta["delta_x"])
            if abs(zdx) <= 1e-12:
                continue
            if backbone == "chgnet":
                ref = total_refs.get(str(row["pair_id"]))
                if ref is None:
                    continue
                err_charge = float(row["charge_native_energy_per_fw"]) - float(ref["charge_total_energy_per_fw"])
                err_discharge = float(row["discharge_native_energy_per_fw"]) - float(ref["discharge_total_energy_per_fw"])
                reference_source = "voltage_pair_entry_total_energy"
            else:
                err_charge = float(row["charge_native_energy_per_fw"]) - float(meta["eform_charge_per_fw"])
                err_discharge = float(row["discharge_native_energy_per_fw"]) - float(meta["eform_discharge_per_fw"])
                reference_source = "eform_main_table_formation_energy"
            scaled = (err_discharge - err_charge) / zdx
            formula_residual = float(meta["average_voltage"]) - float(row["average_voltage_pred"])
            rec = {
                "backbone": display,
                "split": "ALL",
                "fold_id": -1,
                "pair_id": str(row["pair_id"]),
                "working_ion": str(row["working_ion"]),
                "endpoint_id_charge": str(meta["charge_endpoint_id"]),
                "endpoint_id_discharge": str(meta["discharge_endpoint_id"]),
                "energy_type": energy_type,
                "reference_source": reference_source,
                "energy_error_charge": err_charge,
                "energy_error_discharge": err_discharge,
                "energy_error_difference": err_discharge - err_charge,
                "scaled_energy_error_difference": scaled,
                "formula_residual": formula_residual,
            }
            rows.append(rec)
        if not rows:
            audit.append({"backbone": display, "energy_type": energy_type, "status": "skipped", "reason": "no aligned pair rows with strict energy reference"})
            continue
        df = pd.DataFrame(rows)
        x = df["scaled_energy_error_difference"].to_numpy(float)
        y = df["formula_residual"].to_numpy(float)
        slope, intercept = np.polyfit(x, y, 1)
        pred_y = slope * x + intercept
        ss_res = float(np.sum((y - pred_y) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        summary.append(
            {
                "backbone": display,
                "split": "ALL",
                "fold_id": -1,
                "pair_id": "multiple",
                "n_pairs": int(len(df)),
                "energy_type": energy_type,
                "pearson_corr": safe_corr(x, y, "pearson"),
                "spearman_corr": safe_corr(x, y, "spearman"),
                "linear_fit_slope": float(slope),
                "linear_fit_intercept": float(intercept),
                "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else math.nan,
                "mae_propagated_energy_error_approximation": float(np.mean(np.abs(y - x))),
            }
        )
        if backbone == "chgnet":
            reason = "total-energy per-formula-unit route aligned to voltage-pair entry energies and working-ion entry chemical potential"
        else:
            reason = "formation-energy per-formula-unit route aligned to eform main table"
        audit.append({"backbone": display, "energy_type": energy_type, "status": "comparable", "reason": reason})
        pair_rows.extend(rows)
    pair_df = pd.DataFrame(pair_rows)
    if not pair_df.empty:
        pair_df.to_parquet(out_dir / "energy_error_propagation_pairs.parquet", index=False)
    write_csv(out_dir / "energy_error_propagation_summary.csv", summary)
    write_csv(out_dir / "energy_reference_audit.csv", audit)
    write_markdown_table(out_dir / "energy_error_propagation_summary.md", summary, "Endpoint Energy Error Propagation Summary")
    write_energy_audit_md(out_dir / "energy_reference_audit.md", audit)
    return summary, pair_df, audit


def build_total_energy_reference(data_rows: list[dict[str, Any]], raw_path: Path, out_path: Path) -> dict[str, dict[str, Any]]:
    if out_path.exists():
        df = pd.read_csv(out_path)
        return {str(row["pair_id"]): dict(row) for row in df.to_dict(orient="records")}
    pair_meta = {str(row["pair_id"]): row for row in data_rows}
    wanted = set(pair_meta)
    records: list[dict[str, Any]] = []
    if not raw_path.exists():
        write_csv(out_path, [])
        return {}
    with raw_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            battery = json.loads(line)
            battery_id = str(battery.get("battery_id", ""))
            voltage_pairs = ((battery.get("electrode_object") or {}).get("voltage_pairs") or [])
            for idx, vp in enumerate(voltage_pairs):
                pair_id = f"{battery_id}::vp{idx}"
                if pair_id not in wanted:
                    continue
                meta = pair_meta[pair_id]
                try:
                    charge_energy = entry_energy(vp["entry_charge"])
                    discharge_energy = entry_energy(vp["entry_discharge"])
                    ion_energy = entry_energy(vp.get("working_ion_entry") or battery.get("working_ion_entry") or {})
                    ion_atoms = entry_n_atoms(vp.get("working_ion_entry") or battery.get("working_ion_entry") or {})
                    charge_atoms = entry_n_atoms(vp["entry_charge"])
                    discharge_atoms = entry_n_atoms(vp["entry_discharge"])
                    scale_charge = float(meta["scale_charge"])
                    scale_discharge = float(meta["scale_discharge"])
                    charge_per_fw = charge_energy / scale_charge
                    discharge_per_fw = discharge_energy / scale_discharge
                    records.append(
                        {
                            "pair_id": pair_id,
                            "charge_endpoint_id": meta["charge_endpoint_id"],
                            "discharge_endpoint_id": meta["discharge_endpoint_id"],
                            "charge_entry_total_energy": charge_energy,
                            "discharge_entry_total_energy": discharge_energy,
                            "charge_total_energy_per_fw": charge_per_fw,
                            "discharge_total_energy_per_fw": discharge_per_fw,
                            "charge_total_energy_per_atom": charge_energy / charge_atoms,
                            "discharge_total_energy_per_atom": discharge_energy / discharge_atoms,
                            "working_ion_reference_energy_per_atom": ion_energy / ion_atoms,
                            "delta_x": float(meta["delta_x"]),
                            "ion_charge_z": int(meta["ion_charge_z"]),
                            "reference_source": "voltage_pair_entry",
                        }
                    )
                except Exception:
                    continue
    write_csv(out_path, records)
    return {str(row["pair_id"]): row for row in records}


def entry_energy(entry: dict[str, Any]) -> float:
    return float(entry["_energy"])


def entry_n_atoms(entry: dict[str, Any]) -> float:
    comp = entry.get("_composition") or {}
    return float(comp.get("_n_atoms") or 1.0)


def native_energy_path(backbone: str) -> Path | None:
    mapping = {
        "crystalformer": ROOT / "runs" / "crystalformer" / "native_energy_reconstruct" / "crystalformer" / "predictions.csv",
        "alignn": ROOT / "runs" / "alignn" / "native_energy_reconstruct_mp_e_form" / "alignn" / "predictions.csv",
        "m3gnet": ROOT / "runs" / "m3gnet" / "native_energy_reconstruct_eform" / "m3gnet" / "predictions.csv",
        "chgnet": ROOT / "runs" / "chgnet" / "native_energy_reconstruct_030" / "chgnet" / "predictions.csv",
    }
    return mapping.get(backbone)


def write_energy_audit_md(path: Path, rows: list[dict[str, str]]) -> None:
    lines = [
        "# Energy Reference Audit",
        "",
        "Formation-energy backbones are compared against the eform main-table endpoint formation energies.",
        "CHGNet is treated separately as a total-energy route: its endpoint predictions are compared against the voltage-pair `entry_charge` / `entry_discharge` total energies from the raw Materials Project insertion-electrode objects, scaled to per-formula-unit using the same pair records. The working-ion entry energy is the same MP entry chemical potential used in the total-energy voltage reconstruction.",
        "",
        "This separation should be stated in the paper because CHGNet total energies are not directly comparable to formation-energy references without the endpoint total-energy sidecar.",
        "",
    ]
    for row in rows:
        lines.append(f"- {row['backbone']} ({row['energy_type']}): {row['status']} - {row['reason']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def write_report(out_dir: Path, skipped: list[dict[str, str]], learn_rows: list[dict[str, Any]], per_ion_rows: list[dict[str, Any]], occlusion_rows: list[dict[str, Any]], energy_rows: list[dict[str, Any]]) -> None:
    lines = ["# PBERA Residual Diagnostics Report", ""]
    lines.append("## Residual Variance Explained")
    for row in sorted(learn_rows, key=lambda r: (r["backbone"], r["split"])):
        lines.append(f"- {row['backbone']} {row['split']}: residual R2 = {format_value(row['residual_r2'])}, Pearson = {format_value(row['pearson_residual_corr'])}, n = {row['n_samples']}")
    lines.append("")
    lines.append("## LOIO Per-Ion Improvement Ranking")
    for row in sorted(per_ion_rows, key=lambda r: r["absolute_improvement"], reverse=True)[:20]:
        lines.append(f"- {row['backbone']} {row['heldout_ion']}: improvement = {format_value(row['absolute_improvement'])} V, formula MAE = {format_value(row['formula_MAE'])}, PBERA MAE = {format_value(row['PBERA_MAE'])}")
    lines.append("")
    lines.append("## Top Token Occlusion Effects")
    for row in sorted(occlusion_rows, key=lambda r: r["delta_MAE_mean"], reverse=True)[:20]:
        lines.append(f"- {row['backbone']} {row['split']} {row['occlusion_group']}: delta MAE = {format_value(row['delta_MAE_mean'])}, mean abs change = {format_value(row['mean_abs_prediction_change_mean'])}")
    lines.append("")
    lines.append("## Endpoint Energy Error Propagation")
    for row in energy_rows:
        lines.append(f"- {row['backbone']}: Pearson = {format_value(row['pearson_corr'])}, Spearman = {format_value(row['spearman_corr'])}, R2 = {format_value(row['r2'])}, n = {row['n_pairs']}")
    lines.append("")
    lines.append("Paper note: Crystalformer, ALIGNN, and M3GNet use formation-energy endpoint references from the eform main table. CHGNet is reported as a separate total-energy route using voltage-pair entry total energies scaled to per formula unit; this avoids mixing total-energy prediction errors with formation-energy references.")
    lines.append("")
    lines.append("## Skipped / Failed / Non-Comparable")
    if skipped:
        for row in skipped:
            lines.append(f"- {row.get('task')}: {row.get('backbone')} {row.get('split')} - {row.get('reason')}")
    else:
        lines.append("- None")
    (out_dir / "residual_diagnostics_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PBERA residual diagnostics from existing outputs.")
    parser.add_argument("--backbones", nargs="+", default=["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"])
    parser.add_argument("--splits", nargs="+", default=["GF", "ED", "FW", "CS", "LOIO"])
    parser.add_argument("--tasks", nargs="+", default=["learnability", "per_ion", "occlusion", "energy_propagation"])
    parser.add_argument("--data", type=Path, default=Path("data/eform/battery_endpoint_pairs_eform.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/residual_diagnostics"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures/residual_diagnostics"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_plot_style()
    out_dir = args.output_dir
    fig_dir = args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    backbones = [canonical_backbone(name) for name in args.backbones]
    splits = [name.upper() for name in args.splits]
    tasks = set(args.tasks)
    data_rows = read_jsonl(args.data)
    skipped: list[dict[str, str]] = []

    aligned_result = collect_aligned_predictions(backbones, splits)
    aligned = aligned_result.aligned
    skipped.extend(aligned_result.skipped)

    learn_rows: list[dict[str, Any]] = []
    per_fold_rows: list[dict[str, Any]] = []
    per_ion_rows: list[dict[str, Any]] = []
    occlusion_rows: list[dict[str, Any]] = []
    energy_rows: list[dict[str, Any]] = []

    if "learnability" in tasks:
        learn_rows, per_fold_rows = learnability(aligned, out_dir, fig_dir)
    if "per_ion" in tasks:
        per_ion_rows = per_ion_decomposition(aligned, out_dir, fig_dir)
    if "occlusion" in tasks:
        occ_summary, _, _, occ_skipped = run_occlusion(backbones, splits, out_dir, fig_dir)
        occlusion_rows = occ_summary
        skipped.extend(occ_skipped)
    if "energy_propagation" in tasks:
        energy_rows, _, audit = energy_propagation(backbones, aligned, data_rows, out_dir, fig_dir)
        skipped.extend({"task": "energy_propagation", "backbone": row["backbone"], "split": "ALL", "reason": row["reason"]} for row in audit if row["status"] != "comparable")

    write_csv(out_dir / "skipped_items.csv", skipped)
    write_markdown_table(out_dir / "skipped_items.md", skipped, "Skipped / Failed / Non-Comparable Items")
    write_report(out_dir, skipped, learn_rows, per_ion_rows, occlusion_rows, energy_rows)
    print(json.dumps({"output_dir": str(out_dir), "fig_dir": str(fig_dir), "learnability_rows": len(learn_rows), "per_fold_rows": len(per_fold_rows), "per_ion_rows": len(per_ion_rows), "occlusion_rows": len(occlusion_rows), "energy_rows": len(energy_rows), "skipped": len(skipped)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

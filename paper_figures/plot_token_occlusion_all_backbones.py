from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "token_occlusion_summary.csv"
OUT_DIR = ROOT / "figures" / "residual_diagnostics"
OUT_STEM = "token_occlusion_delta_mae_all_backbones_loio"

SPLIT = "LOIO"
BACKBONE_ORDER = ["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"]
GROUP_LABELS = {
    "charge_endpoint": "Charge endpoint",
    "discharge_endpoint": "Discharge endpoint",
    "signed_difference": "Signed diff.",
    "absolute_difference": "Absolute diff.",
    "elementwise_product": "Elementwise product",
    "working_ion": "Working ion",
    "cross_attention": "Cross attention",
    "learned_relation_tokens": "Relation tokens",
    "dual_pair_branch": "Dual pair branch",
}
PAPER_COLORS = [
    "#83B1FF",
    "#B8E5FA",
    "#F7A6AC",
    "#D199FF",
    "#EEC78A",
    "#CBE4B1",
    "#F3BBB1",
    "#EEE9A2",
    "#B3DDCB",
    "#F7B2C7",
]
MISSING_COLOR = "#777777"
GRID_COLOR = "#b8b8b8"


def apply_style() -> None:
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
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 7.5,
            "axes.axisbelow": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.55,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_split_data(path: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["split"].eq(split)].copy()
    df["group_label"] = df["occlusion_group"].map(GROUP_LABELS).fillna(df["occlusion_group"])
    return df


def group_order(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return list(GROUP_LABELS)
    ordered = (
        df.groupby("occlusion_group")["delta_MAE_mean"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    return ordered


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_split_data(DATA_PATH, SPLIT)
    groups = group_order(df)
    labels = [GROUP_LABELS.get(group, group) for group in groups]
    color_map = {group: PAPER_COLORS[::-1][idx % len(PAPER_COLORS)] for idx, group in enumerate(groups)}

    available_backbones = [backbone for backbone in BACKBONE_ORDER if backbone in set(df["backbone"])]
    if not available_backbones:
        raise ValueError(f"No token occlusion rows found for split={SPLIT}")

    xmax = float(df["delta_MAE_mean"].max()) * 1.18
    fig_width = 3.5 * len(available_backbones)
    fig, axes = plt.subplots(1, len(available_backbones), figsize=(fig_width, 3.8), constrained_layout=False, sharex=True)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.82, bottom=0.18, wspace=0.22)
    axes_flat = np.atleast_1d(axes).ravel()

    y = np.arange(len(groups))
    for ax, backbone in zip(axes_flat, available_backbones, strict=True):
        sub = df[df["backbone"].eq(backbone)].set_index("occlusion_group")
        values = [float(sub.loc[group, "delta_MAE_mean"]) if group in sub.index else np.nan for group in groups]
        colors = [color_map[group] for group in groups]
        bars = ax.barh(y, values, color=colors, edgecolor="black", linewidth=0.55, zorder=3)
        for bar, value in zip(bars, values):
            if not np.isfinite(value):
                continue
            ax.text(
                value + xmax * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                ha="left",
                va="center",
                fontsize=7.2,
                color="black",
            )
        ax.set_yticks(y, labels)
        if ax is not axes_flat[0]:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_xlim(0, xmax)
        ax.set_title(backbone, pad=5)
        ax.grid(axis="x", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")

    fig.suptitle(f"Token occlusion delta MAE across backbones ({SPLIT})", y=0.965, fontsize=12)
    fig.supxlabel("Delta MAE after occlusion relative to full PBERA (V)", y=0.045, fontsize=9)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

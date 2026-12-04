from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "energy_error_propagation_pairs.parquet"
OUT_DIR = ROOT / "figures" / "residual_diagnostics"
OUT_STEM = "energy_error_propagation_all_backbones"

BACKBONE_ORDER = ["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"]
ION_ORDER = ["Li", "Mg", "Ca", "Na", "Zn", "K", "Y", "Al", "Rb", "Cs"]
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
GRID_COLOR = "#b8b8b8"
FIG_LEFT = 0.10
FIG_RIGHT = 0.87
FIG_TOP = 0.82
FIG_BOTTOM = 0.11
FIG_WSPACE = 0.05
FIG_HSPACE = 0.30
PANEL_CENTER_X = (FIG_LEFT + FIG_RIGHT) / 2.0 - 0.05
# 坐标轴范围留白比例。数值越大，每个小图的 x/y 范围越宽。
AXIS_PAD_FRACTION = 0.18
# 参考线和拟合线只覆盖数据主体范围，避免在大留白坐标轴里拉得过长。
LINE_PAD_FRACTION = 0.08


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
            "mathtext.fontset": "stix",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3 or np.std(x[mask]) <= 1e-12 or np.std(y[mask]) <= 1e-12:
        return float("nan")
    return float(pearsonr(x[mask], y[mask]).statistic if kind == "pearson" else spearmanr(x[mask], y[mask]).statistic)


def r2_from_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return float(slope), float(intercept), r2


def padded_square_limits(x: np.ndarray, y: np.ndarray, pad_fraction: float = AXIS_PAD_FRACTION) -> tuple[float, float]:
    """Return identical x/y limits with padding so every panel is a true square data box."""
    lower = float(np.nanmin(np.r_[x, y]))
    upper = float(np.nanmax(np.r_[x, y]))
    span = upper - lower
    if span <= 1e-12:
        span = 1.0
    padding = span * pad_fraction
    return lower, upper + padding


def padded_line_range(x: np.ndarray, y: np.ndarray, pad_fraction: float = LINE_PAD_FRACTION) -> tuple[float, float]:
    lower = float(np.nanmin(np.r_[x, y]))
    upper = float(np.nanmax(np.r_[x, y]))
    span = upper - lower
    if span <= 1e-12:
        span = 1.0
    padding = span * pad_fraction
    return lower - padding, upper + padding


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH)
    ions = [ion for ion in ION_ORDER if ion in set(df["working_ion"])]
    color_map = {ion: PAPER_COLORS[idx % len(PAPER_COLORS)] for idx, ion in enumerate(ions)}

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.8), constrained_layout=False, sharex=False, sharey=False)
    fig.subplots_adjust(left=FIG_LEFT, right=FIG_RIGHT, top=FIG_TOP, bottom=FIG_BOTTOM, wspace=FIG_WSPACE, hspace=FIG_HSPACE)
    axes_flat = axes.ravel()

    for ax, backbone in zip(axes_flat, BACKBONE_ORDER, strict=True):
        sub = df[df["backbone"] == backbone].copy()
        x = sub["scaled_energy_error_difference"].to_numpy(float)
        y = sub["formula_residual"].to_numpy(float)
        slope, intercept, r2 = r2_from_fit(x, y)
        pearson = safe_corr(x, y, "pearson")
        spearman = safe_corr(x, y, "spearman")

        for ion in ions:
            group = sub[sub["working_ion"] == ion]
            if group.empty:
                continue
            ax.scatter(
                group["scaled_energy_error_difference"],
                group["formula_residual"],
                s=24,
                alpha=0.82,
                color=color_map[ion],
                edgecolors="none",
                label=ion,
            )

        lim0, lim1 = padded_square_limits(x, y)
        ax.set_xlim(lim0, lim1)
        ax.set_ylim(lim0, lim1)

        line0, line1 = padded_line_range(x, y)
        xs = np.linspace(line0, line1, 200)
        ax.plot(xs, slope * xs + intercept, color="#6f6f6f", linewidth=1.0)
        ax.plot(xs, xs, color="black", linestyle="--", linewidth=0.8, alpha=0.65)
        ax.text(
            0.04,
            0.96,
            f"Pearson = {pearson:.3f}\nSpearman = {spearman:.3f}\n$R^2$ = {r2:.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
        )
        ax.set_title(backbone)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_aspect("equal", adjustable="box")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(PANEL_CENTER_X, 0.915),
        ncol=10,
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.75,
        borderaxespad=0.0,
        markerscale=1.1,
    )
    fig.supxlabel("Scaled endpoint energy error difference", x=PANEL_CENTER_X, y=0.045, fontsize=10)
    fig.supylabel("Formula residual (V)", x=0.048, fontsize=10)
    fig.suptitle("Endpoint energy error propagation across backbones", x=PANEL_CENTER_X, fontsize=12, y=0.97)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

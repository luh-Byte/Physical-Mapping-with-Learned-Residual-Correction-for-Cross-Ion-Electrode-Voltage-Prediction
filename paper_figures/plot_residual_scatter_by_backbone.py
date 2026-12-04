from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "residual_predictions_aligned.parquet"
DEFAULT_OUT_DIR = ROOT / "figures" / "residual_diagnostics"
DEFAULT_OUT_STEM = "residual_scatter_all_backbones"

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
AXIS_PAD_FRACTION = 0.10
# 控制 y=x 参考线长度。数值越小，线越贴近数据主体；数值越大，线越接近整幅坐标轴。
LINE_PAD_FRACTION = 0.02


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
            "axes.axisbelow": True,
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
    if kind == "pearson":
        return float(pearsonr(x[mask], y[mask]).statistic)
    return float(spearmanr(x[mask], y[mask]).statistic)


def residual_r2(residual_true: np.ndarray, residual_pred: np.ndarray) -> float:
    mask = np.isfinite(residual_true) & np.isfinite(residual_pred)
    if int(mask.sum()) < 3:
        return float("nan")
    denom = float(np.var(residual_true[mask]))
    if denom <= 1e-12:
        return float("nan")
    return float(1.0 - np.var(residual_true[mask] - residual_pred[mask]) / denom)


def padded_square_limits(x: np.ndarray, y: np.ndarray, pad_fraction: float = AXIS_PAD_FRACTION) -> tuple[float, float]:
    lower = float(np.nanmin(np.r_[x, y]))
    upper = float(np.nanmax(np.r_[x, y]))
    span = upper - lower
    if span <= 1e-12:
        span = 1.0
    pad = span * pad_fraction
    return lower - pad, upper + pad


def padded_line_range(x: np.ndarray, y: np.ndarray, pad_fraction: float = LINE_PAD_FRACTION) -> tuple[float, float]:
    lower = float(np.nanmin(np.r_[x, y]))
    upper = float(np.nanmax(np.r_[x, y]))
    span = upper - lower
    if span <= 1e-12:
        span = 1.0
    pad = span * pad_fraction
    return lower - pad, upper + pad


def plot_one_panel(ax: plt.Axes, df: pd.DataFrame, backbone: str, split: str, ions: list[str], color_map: dict[str, str]) -> None:
    sub = df[df["backbone"].eq(backbone) & df["split"].eq(split)].copy()
    if sub.empty:
        ax.set_axis_off()
        ax.set_title(f"{backbone}\nno data")
        return

    x = sub["residual_true"].to_numpy(float)
    y = sub["residual_pred"].to_numpy(float)
    pearson = safe_corr(x, y, "pearson")
    spearman = safe_corr(x, y, "spearman")
    r2 = residual_r2(x, y)

    for ion in ions:
        group = sub[sub["working_ion"].eq(ion)]
        if group.empty:
            continue
        ax.scatter(
            group["residual_true"],
            group["residual_pred"],
            s=18,
            alpha=0.78,
            color=color_map[ion],
            edgecolors="none",
            label=ion,
            zorder=3,
        )

    lim0, lim1 = padded_square_limits(x, y)
    ax.set_xlim(lim0, lim1)
    ax.set_ylim(lim0, lim1)

    line0, line1 = padded_line_range(x, y)
    ax.plot([line0, line1], [line0, line1], color="black", linewidth=0.9, linestyle="--", alpha=0.72, zorder=2)
    ax.grid(alpha=0.42, zorder=0)
    ax.text(
        0.04,
        0.96,
        f"Pearson = {pearson:.3f}\nSpearman = {spearman:.3f}\nResidual $R^2$ = {r2:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
    )
    ax.set_title(backbone)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal", adjustable="box")


def plot_all_backbones(df: pd.DataFrame, split: str, backbones: list[str], out_dir: Path, out_stem: str) -> Path:
    split_df = df[df["split"].eq(split)].copy()
    if split_df.empty:
        raise ValueError(f"No aligned residual rows found for split={split}")

    ions = [ion for ion in ION_ORDER if ion in set(split_df["working_ion"])]
    extra_ions = sorted(set(split_df["working_ion"]) - set(ions))
    ions.extend(extra_ions)
    color_map = {ion: PAPER_COLORS[idx % len(PAPER_COLORS)] for idx, ion in enumerate(ions)}

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.8), constrained_layout=False, sharex=False, sharey=False)
    fig.subplots_adjust(left=FIG_LEFT, right=FIG_RIGHT, top=FIG_TOP, bottom=FIG_BOTTOM, wspace=FIG_WSPACE, hspace=FIG_HSPACE)
    axes_flat = axes.ravel()

    for ax, backbone in zip(axes_flat, backbones, strict=False):
        plot_one_panel(ax, df, backbone, split, ions, color_map)

    for ax in axes_flat[len(backbones):]:
        ax.set_axis_off()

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
    fig.supxlabel(
        r"$r_{\mathrm{formula}} = V_{\mathrm{true}} - V_{\mathrm{formula}}$ (V)",
        x=PANEL_CENTER_X,
        y=0.045,
        fontsize=10,
    )
    fig.supylabel(
        r"$\hat{r}_{\theta} = V_{\mathrm{hybrid}} - V_{\mathrm{formula}}$ (V)",
        x=0.048,
        fontsize=10,
    )
    fig.suptitle(f"Residual learnability across backbones ({split})", x=PANEL_CENTER_X, fontsize=12, y=0.97)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{out_stem}_{split.lower()}"
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot PBERA residual learnability scatter figures by backbone.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-stem", default=DEFAULT_OUT_STEM)
    parser.add_argument("--split", default="LOIO")
    parser.add_argument("--backbones", nargs="+", default=BACKBONE_ORDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_style()
    df = pd.read_parquet(args.data)
    stem = plot_all_backbones(df, args.split, args.backbones, args.out_dir, args.out_stem)
    print(f"wrote {stem.name}")


if __name__ == "__main__":
    main()

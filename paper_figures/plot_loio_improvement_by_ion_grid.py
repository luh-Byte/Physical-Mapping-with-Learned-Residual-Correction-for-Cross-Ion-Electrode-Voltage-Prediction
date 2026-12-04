from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "per_ion_residual_decomposition.csv"
OUT_DIR = ROOT / "figures" / "residual_diagnostics"
OUT_STEM = "loio_improvement_by_ion_grid"

ION_ORDER = ["Li", "Mg", "Ca", "Na", "Zn", "K", "Y", "Al", "Rb", "Cs"]
BACKBONE_ORDER = ["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"]
BACKBONE_COLORS = {
    "Crystalformer": "#83B1FF",
    "CHGNet": "#B8E5FA",
    "ALIGNN": "#F7A6AC",
    "M3GNet": "#D199FF",
}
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
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.axisbelow": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.55,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_loio_improvement(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["split"].eq("LOIO")].copy()
    df["heldout_ion"] = pd.Categorical(df["heldout_ion"], categories=ION_ORDER, ordered=True)
    df["backbone"] = pd.Categorical(df["backbone"], categories=BACKBONE_ORDER, ordered=True)
    df["improvement"] = df["formula_MAE"] - df["PBERA_MAE"]
    return df.sort_values(["heldout_ion", "backbone"]).reset_index(drop=True)


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_loio_improvement(DATA_PATH)

    y_values = df["improvement"].to_numpy(float)
    y_min = min(0.0, float(np.nanmin(y_values))) - 0.015
    y_max = max(0.0, float(np.nanmax(y_values))) + 0.025

    fig, axes = plt.subplots(2, 5, figsize=(8.4, 3.9), constrained_layout=False, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.82, bottom=0.18, wspace=0.18, hspace=0.34)
    axes_flat = axes.ravel()

    x = np.arange(len(BACKBONE_ORDER))
    for ax, ion in zip(axes_flat, ION_ORDER, strict=True):
        sub = df[df["heldout_ion"].astype(str).eq(ion)].set_index("backbone")
        values = [float(sub.loc[backbone, "improvement"]) for backbone in BACKBONE_ORDER]
        colors = [BACKBONE_COLORS[backbone] for backbone in BACKBONE_ORDER]
        bars = ax.bar(x, values, width=0.62, color=colors, edgecolor="black", linewidth=0.55, zorder=3)
        for bar, value in zip(bars, values):
            label_y = max(value, 0) + 0.006
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                f"{value:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color="black",
                zorder=4,
            )
        ax.axhline(0, color="black", linewidth=0.75, zorder=2)
        ax.set_xlabel(ion, fontsize=9, labelpad=6)
        ax.set_ylim(y_min, y_max)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.grid(axis="y", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")
        if ax not in (axes[0, 0], axes[1, 0]):
            ax.tick_params(axis="y", left=False, labelleft=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BACKBONE_COLORS[backbone], edgecolor="black", linewidth=0.55)
        for backbone in BACKBONE_ORDER
    ]
    fig.legend(
        handles,
        BACKBONE_ORDER,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=4,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.1,
    )
    fig.suptitle("LOIO residual-correction improvement by working ion", y=0.98, fontsize=12)
    fig.supylabel("Formula-only MAE - PBERA MAE (V)", x=0.02, fontsize=9)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

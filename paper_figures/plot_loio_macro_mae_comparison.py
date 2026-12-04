from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "per_ion_residual_decomposition.csv"
OUT_DIR = ROOT / "figures" / "residual_diagnostics"
OUT_STEM = "loio_macro_mae_comparison"

BACKBONE_ORDER = ["Crystalformer", "CHGNet", "ALIGNN", "M3GNet"]
BASELINE_COLOR = "#B8E5FA"
PBERA_COLOR = "#F7A6AC"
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
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.axisbelow": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_macro_mae(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["split"].eq("LOIO")].copy()
    grouped = (
        df.groupby("backbone", as_index=False)
        .agg(
            formula_macro_mae=("formula_MAE", "mean"),
            pbera_macro_mae=("PBERA_MAE", "mean"),
            n_heldout_ions=("heldout_ion", "nunique"),
        )
        .assign(improvement=lambda x: x["formula_macro_mae"] - x["pbera_macro_mae"])
    )
    grouped["backbone"] = pd.Categorical(grouped["backbone"], categories=BACKBONE_ORDER, ordered=True)
    return grouped.sort_values("backbone").reset_index(drop=True)


def add_value_labels(ax: plt.Axes, bars, values: np.ndarray) -> None:
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.006,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="black",
        )


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    macro = load_macro_mae(DATA_PATH)

    x = np.arange(len(macro))
    width = 0.24
    formula = macro["formula_macro_mae"].to_numpy(float)
    pbera = macro["pbera_macro_mae"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    bars_formula = ax.bar(
        x - width / 2,
        formula,
        width=width,
        label="Formula baseline",
        color=BASELINE_COLOR,
        edgecolor="black",
        linewidth=0.7,
        zorder=3,
    )
    bars_pbera = ax.bar(
        x + width / 2,
        pbera,
        width=width,
        label="PBERA",
        color=PBERA_COLOR,
        edgecolor="black",
        linewidth=0.7,
        zorder=3,
    )

    add_value_labels(ax, bars_formula, formula)
    add_value_labels(ax, bars_pbera, pbera)

    for idx, row in macro.iterrows():
        y = max(float(row["formula_macro_mae"]), float(row["pbera_macro_mae"])) + 0.04
        ax.text(
            idx,
            y,
            f"$\\Delta$={row['improvement']:.3f} V",
            ha="center",
            va="bottom",
            fontsize=10,
            color="black",
        )

    ax.set_xticks(x, macro["backbone"].astype(str))
    ax.set_ylabel("LOIO macro MAE (V)")
    ax.set_title("LOIO macro MAE comparison across pretrained backbones", pad=24)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2)
    ax.grid(axis="y", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")
    ax.set_ylim(0, max(formula.max(), pbera.max()) * 1.18)
    ax.set_yticks(np.arange(0, 0.46, 0.1))
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{OUT_STEM}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

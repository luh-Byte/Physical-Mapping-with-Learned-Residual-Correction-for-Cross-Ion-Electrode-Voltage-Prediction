from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "analysis" / "residual_diagnostics" / "per_ion_residual_decomposition.csv"
DEFAULT_OUT_DIR = ROOT / "figures" / "residual_diagnostics"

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
POINT_ALPHA = 1.0
POINT_MIN_SIZE = 105
POINT_MAX_SIZE = 470
X_AXIS_PAD_FRACTION = 0.045
Y_AXIS_PAD_FRACTION = 0.12
LABEL_BASE_OFFSET = 8
LABEL_SIZE_OFFSET_SCALE = 0.38
TREND_LINE_COLOR = "#9a9a9a"
TREND_LINE_WIDTH = 0.95
TREND_POLY_DEGREE = 2


def slug(value: str) -> str:
    return value.lower().replace("/", "_").replace(" ", "_")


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


def padded_limits(values: pd.Series, pad_fraction: float) -> tuple[float, float]:
    lower = float(values.min())
    upper = float(values.max())
    span = upper - lower
    if span <= 1e-12:
        span = 1.0
    pad = span * pad_fraction
    return lower - pad, upper + pad


def size_by_samples(n_samples: pd.Series) -> np.ndarray:
    values = n_samples.to_numpy(float)
    vmax = float(np.nanmax(values))
    if vmax <= 1e-12:
        return np.full(len(values), POINT_MIN_SIZE)
    scaled = np.sqrt(values / vmax)
    return POINT_MIN_SIZE + (POINT_MAX_SIZE - POINT_MIN_SIZE) * scaled


def plot_one(df: pd.DataFrame, backbone: str, out_dir: Path) -> Path | None:
    sub = df[df["backbone"].eq(backbone) & df["split"].eq("LOIO")].copy()
    if sub.empty:
        print(f"skip {backbone}: no LOIO per-ion rows")
        return None

    sub["heldout_ion"] = pd.Categorical(sub["heldout_ion"], categories=ION_ORDER, ordered=True)
    sub = sub.sort_values("heldout_ion")
    color_map = {ion: PAPER_COLORS[idx % len(PAPER_COLORS)] for idx, ion in enumerate(ION_ORDER)}
    colors = [color_map[str(ion)] for ion in sub["heldout_ion"]]
    sizes = size_by_samples(sub["n_samples"])

    fig, ax = plt.subplots(figsize=(4.5, 3.8), constrained_layout=True)
    ax.scatter(
        sub["formula_MAE"],
        sub["absolute_improvement"],
        s=sizes,
        color=colors,
        alpha=POINT_ALPHA,
        edgecolor="black",
        linewidth=0.65,
        zorder=3,
    )
    x = sub["formula_MAE"].to_numpy(float)
    y = sub["absolute_improvement"].to_numpy(float)
    if len(sub) > TREND_POLY_DEGREE and np.std(x) > 1e-12:
        coeffs = np.polyfit(x, y, TREND_POLY_DEGREE)
        xs = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 200)
        ax.plot(xs, np.polyval(coeffs, xs), color=TREND_LINE_COLOR, linewidth=TREND_LINE_WIDTH, zorder=2)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.85, alpha=0.72, zorder=2)

    for _, row in sub.iterrows():
        ion = str(row["heldout_ion"])
        point_size = float(sizes[sub.index.get_loc(row.name)])
        label_y_offset = LABEL_BASE_OFFSET + np.sqrt(point_size) * LABEL_SIZE_OFFSET_SCALE
        ax.annotate(
            ion,
            xy=(float(row["formula_MAE"]), float(row["absolute_improvement"])),
            xytext=(0, label_y_offset),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.5,
            color="black",
            zorder=4,
        )

    x0, x1 = padded_limits(sub["formula_MAE"], X_AXIS_PAD_FRACTION)
    y0, y1 = padded_limits(sub["absolute_improvement"], Y_AXIS_PAD_FRACTION)
    ax.set_xlim(max(0.0, x0), x1)
    ax.set_ylim(min(0.0, y0), y1)
    ax.grid(alpha=0.42, zorder=0)
    ax.set_xlabel("Formula-only MAE (V)")
    ax.set_ylabel("MAE improvement by PBERA (V)")
    ax.set_title(f"{backbone} LOIO improvement vs formula error")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 两个空点只用于说明点大小和样本量的关系。
    size_handles = [
        ax.scatter([], [], s=POINT_MIN_SIZE, color="white", edgecolor="black", linewidth=0.65, label="fewer pairs"),
        ax.scatter([], [], s=POINT_MAX_SIZE, color="white", edgecolor="black", linewidth=0.65, label="more pairs"),
    ]
    ax.legend(
        handles=size_handles,
        frameon=False,
        loc="upper left",
        scatterpoints=1,
        handletextpad=0.6,
        handleheight=2.1,
        borderaxespad=0.3,
        labelspacing=1.15,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"per_ion_improvement_vs_formula_error_{slug(backbone)}"
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot LOIO formula error scale versus PBERA residual-correction improvement.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--backbones", nargs="+", default=BACKBONE_ORDER)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_style()
    df = pd.read_csv(args.data)
    written = []
    for backbone in args.backbones:
        stem = plot_one(df, backbone, args.out_dir)
        if stem is not None:
            written.append(stem.name)
    if written:
        print("wrote " + ", ".join(written))


if __name__ == "__main__":
    main()

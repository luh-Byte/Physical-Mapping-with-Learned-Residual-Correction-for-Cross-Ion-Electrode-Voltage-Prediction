from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


DATA_PATH = Path("data/eform/battery_endpoint_pairs_eform.jsonl")
OUT_DIR = Path("figures")
ION_ORDER = ["Li", "Mg", "Ca", "Na", "Zn", "K", "Y", "Al", "Rb", "Cs"]

COUNT_COLUMNS = ["Pairs", "Unique endpoints", "Charged endpoints", "Discharged endpoints", "Role-overlap endpoints"]
RATIO_COLUMNS = ["Unique endpoints / pair", "Role-overlap / pair (%)"]

LATTE = {
    "base": "#eff1f5",
    "surface0": "#ccd0da",
    "surface1": "#bcc0cc",
    "text": "#4c4f69",
    "subtext1": "#5c5f77",
    "blue": "#1e66f5",
    "mauve": "#8839ef",
    "teal": "#179299",
    "green": "#40a02b",
    "peach": "#fe640b",
    "red": "#d20f39",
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
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "grid.color": LATTE["surface0"],
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_stats(path: Path) -> dict[str, dict[str, float]]:
    stats = {
        ion: {
            "pairs": 0,
            "charge": set(),
            "discharge": set(),
        }
        for ion in ION_ORDER
    }
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ion = str(row["working_ion"])
            if ion not in stats:
                stats[ion] = {"pairs": 0, "charge": set(), "discharge": set()}
            stats[ion]["pairs"] += 1
            stats[ion]["charge"].add(str(row["charge_endpoint_id"]))
            stats[ion]["discharge"].add(str(row["discharge_endpoint_id"]))

    out: dict[str, dict[str, float]] = {}
    for ion, item in stats.items():
        charge = item["charge"]
        discharge = item["discharge"]
        pairs = int(item["pairs"])
        unique = len(charge | discharge)
        overlap = len(charge & discharge)
        out[ion] = {
            "Pairs": float(pairs),
            "Unique endpoints": float(unique),
            "Charged endpoints": float(len(charge)),
            "Discharged endpoints": float(len(discharge)),
            "Role-overlap endpoints": float(overlap),
            "Unique endpoints / pair": unique / pairs if pairs else 0.0,
            "Role-overlap / pair (%)": overlap / pairs * 100.0 if pairs else 0.0,
        }
    return out


def column_normalize(values: np.ndarray) -> np.ndarray:
    mins = values.min(axis=0, keepdims=True)
    maxs = values.max(axis=0, keepdims=True)
    denom = np.where((maxs - mins) > 0, maxs - mins, 1.0)
    return (values - mins) / denom


def draw_heatmap(ax: plt.Axes, data: np.ndarray, labels: list[str], columns: list[str], title: str, value_format: str) -> None:
    normalized = column_normalize(data)
    cmap = LinearSegmentedColormap.from_list(
        "paper_heat",
        ["#ffffff", PAPER_COLORS[1], PAPER_COLORS[0], PAPER_COLORS[8]],
    )
    image = ax.imshow(normalized, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title(title, pad=8)
    ax.set_xticks(range(len(columns)), columns, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            text_color = "white" if normalized[row_idx, col_idx] > 0.62 else "black"
            ax.text(
                col_idx,
                row_idx,
                value_format.format(data[row_idx, col_idx]),
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.8,
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = load_stats(DATA_PATH)

    count_data = np.asarray([[stats[ion][col] for col in COUNT_COLUMNS] for ion in ION_ORDER], dtype=float)
    ratio_data = np.asarray([[stats[ion][col] for col in RATIO_COLUMNS] for ion in ION_ORDER], dtype=float)

    fig, (ax_counts, ax_ratios) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.7),
        gridspec_kw={"width_ratios": [2.25, 1.0], "wspace": 0.24},
        constrained_layout=True,
    )
    fig.suptitle("Endpoint reuse statistics by working ion", color="black", fontsize=12, y=1.06)

    draw_heatmap(ax_counts, count_data, ION_ORDER, COUNT_COLUMNS, "Endpoint counts", "{:.0f}")
    draw_heatmap(ax_ratios, ratio_data, ION_ORDER, RATIO_COLUMNS, "Endpoint reuse ratios", "{:.2f}")

    ax_ratios.set_yticklabels([])
    ax_counts.set_ylabel("Working ion")

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"figS1_endpoint_statistics_by_ion.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

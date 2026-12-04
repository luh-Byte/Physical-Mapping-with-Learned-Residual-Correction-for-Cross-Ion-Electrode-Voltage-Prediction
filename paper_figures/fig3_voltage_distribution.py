from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "eform" / "battery_endpoint_pairs_eform.jsonl"
OUT_DIR = ROOT / "figures"
ION_ORDER = ["Li", "Mg", "Ca", "Na", "Zn", "K", "Y", "Al", "Rb", "Cs"]

# 与 fig2_working_ion_distribution.py 保持一致的论文主题色。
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
TEXT_COLOR = "black"
COLOR_ALPHA = 1.0
LINEAR_VOLTAGE_RANGE = (-3.0, 7.0)
TAIL_COMPRESSION = 0.18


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
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_voltage_rows(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    all_values: list[float] = []
    by_ion: dict[str, list[float]] = {ion: [] for ion in ION_ORDER}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get("average_voltage", row.get("voltage"))
            if value is None:
                continue
            voltage = float(value)
            if not np.isfinite(voltage):
                continue
            ion = str(row["working_ion"])
            all_values.append(voltage)
            by_ion.setdefault(ion, []).append(voltage)
    return np.asarray(all_values, dtype=float), {ion: np.asarray(by_ion.get(ion, []), dtype=float) for ion in ION_ORDER}


def with_alpha(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    value = hex_color.lstrip("#")
    if len(value) == 8:
        value = value[:6]
    r = int(value[0:2], 16) / 255.0
    g = int(value[2:4], 16) / 255.0
    b = int(value[4:6], 16) / 255.0
    return r, g, b, alpha


def compress_voltage_axis(values: np.ndarray | float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low, high = LINEAR_VOLTAGE_RANGE
    return np.where(
        values > high,
        high + (values - high) * TAIL_COMPRESSION,
        np.where(values < low, low + (values - low) * TAIL_COMPRESSION, values),
    )


def expand_voltage_axis(values: np.ndarray | float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    low, high = LINEAR_VOLTAGE_RANGE
    return np.where(
        values > high,
        high + (values - high) / TAIL_COMPRESSION,
        np.where(values < low, low + (values - low) / TAIL_COMPRESSION, values),
    )


def apply_compressed_voltage_axis(ax: plt.Axes, axis: str) -> None:
    scale_kwargs = {"functions": (compress_voltage_axis, expand_voltage_axis)}
    ticks = [-8, -3, 0, 2, 4, 6, 7, 15, 33]
    if axis == "x":
        ax.set_xscale("function", **scale_kwargs)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(tick) for tick in ticks])
    elif axis == "y":
        ax.set_yscale("function", **scale_kwargs)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(tick) for tick in ticks])
    else:
        raise ValueError(f"Unsupported axis: {axis}")


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    voltages, by_ion = load_voltage_rows(DATA_PATH)
    mean = float(np.mean(voltages))
    median = float(np.median(voltages))

    fig, (ax_hist, ax_violin) = plt.subplots(2, 1, figsize=(6.4, 5.2), constrained_layout=True)
    fig.suptitle("Average-voltage label distribution: overall and by working ion", y=1.06, fontsize=12)

    bins = np.unique(
        np.r_[
            np.linspace(np.floor(voltages.min() * 2) / 2, LINEAR_VOLTAGE_RANGE[0], 10),
            np.linspace(LINEAR_VOLTAGE_RANGE[0], LINEAR_VOLTAGE_RANGE[1], 46),
            np.linspace(LINEAR_VOLTAGE_RANGE[1], np.ceil(voltages.max() * 2) / 2, 10),
        ]
    )
    ax_hist.hist(
        voltages,
        bins=bins,
        density=True,
        color=with_alpha(PAPER_COLORS[0], 0.72),
        edgecolor="black",
        linewidth=0.5,
        label="Histogram",
    )
    x_grid = np.linspace(bins[0], bins[-1], 700)
    kde = gaussian_kde(voltages)
    ax_hist.plot(x_grid, kde(x_grid), color=PAPER_COLORS[8], linewidth=1.8, label="Density curve")
    ax_hist.axvline(mean, color=PAPER_COLORS[3], linewidth=1.2, linestyle="-", label=f"Mean = {mean:.2f} V")
    ax_hist.axvline(median, color=PAPER_COLORS[1], linewidth=1.2, linestyle="-.", label=f"Median = {median:.2f} V")
    ax_hist.axvline(4.0, color=PAPER_COLORS[6], linewidth=1.2, linestyle="--", label="4.0 V threshold")
    # 变间距 x 轴：[-3, 7] V 主体区间保持线性，极端长尾压缩显示；数据不筛选、不截断。
    apply_compressed_voltage_axis(ax_hist, "x")
    ax_hist.set_xlabel("Average voltage (V)")
    ax_hist.set_ylabel("Density")
    handles, labels = ax_hist.get_legend_handles_labels()
    order = [labels.index(name) for name in ["Histogram", "Density curve", f"Mean = {mean:.2f} V", f"Median = {median:.2f} V", "4.0 V threshold"]]
    ax_hist.legend([handles[idx] for idx in order], [labels[idx] for idx in order], frameon=False, loc="upper right")

    violin_data = [by_ion[ion] for ion in ION_ORDER]
    parts = ax_violin.violinplot(violin_data, showmeans=False, showmedians=False, showextrema=False)
    for idx, body in enumerate(parts["bodies"]):
        body.set_facecolor(with_alpha(PAPER_COLORS[idx % len(PAPER_COLORS)], COLOR_ALPHA))
        body.set_edgecolor("black")
        body.set_alpha(0.72)
        body.set_linewidth(0.6)
    box = ax_violin.boxplot(
        violin_data,
        widths=0.18,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": TEXT_COLOR, "linewidth": 1.2},
        boxprops={"facecolor": "white", "edgecolor": TEXT_COLOR, "linewidth": 0.8},
        whiskerprops={"color": TEXT_COLOR, "linewidth": 0.8},
        capprops={"color": TEXT_COLOR, "linewidth": 0.8},
    )
    for patch in box["boxes"]:
        patch.set_alpha(0.78)
    ax_violin.axhline(4.0, color=PAPER_COLORS[6], linewidth=1.2, linestyle="--", label="4.0 V threshold")
    # 变间距 y 轴：[-3, 7] V 主体区间保持线性，极端长尾压缩显示；所有数据都参与小提琴图。
    apply_compressed_voltage_axis(ax_violin, "y")
    ax_violin.set_xlabel("Working ion")
    ax_violin.set_ylabel("Average voltage (V)")
    ax_violin.set_xticks(range(1, len(ION_ORDER) + 1), ION_ORDER)
    ax_violin.legend(frameon=False, loc="upper right")

    for ax in (ax_hist, ax_violin):
        ax.grid(axis="y", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")
        ax.tick_params(axis="both", colors="black")

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig3_voltage_distribution.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

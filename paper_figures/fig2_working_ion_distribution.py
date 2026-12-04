from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "eform" / "battery_endpoint_pairs_eform.jsonl"
OUT_DIR = ROOT / "figures"
# 主配色循环，对应 Li、Mg、Ca、Na、Zn、K、Y、Al、Rb、Cs。
# 这里保持短列表，保证主条形图和右下角环形小图使用同一套离子颜色。
# #859BFF,#AE85FF,#F785FF,#FF85D6,#FF8597,#FFC685,#F9FF85,#97FF85,#85FFB8,#85FFDE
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

# 所有填充图形的全局透明度。
# 1.0 表示不透明；0.6 表示 60% 透明度，会更柔和。
COLOR_ALPHA = 1.0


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
            "font.size": 12,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "grid.color": "#d9d9d9",
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_counts(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            counts[str(row["working_ion"])] += 1
    return counts


def with_alpha(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    value = hex_color.lstrip("#")
    if len(value) == 8:
        value = value[:6]
    r = int(value[0:2], 16) / 255.0
    g = int(value[2:4], 16) / 255.0
    b = int(value[4:6], 16) / 255.0
    return r, g, b, alpha


def add_share_sunburst(ax: plt.Axes, counts: Counter[str]) -> None:
    total = sum(counts.values())
    ions = [ion for ion, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)]
    other_count = total - counts["Li"] - counts["Mg"]

    # 右下角小图在主坐标轴中的位置：[left, bottom, width, height]。
    # 调大 width/height 会放大小图；调 left/bottom 会移动小图位置。
    inset = ax.inset_axes([0.4, 0.06, 0.6, 0.6], projection="polar")

    # 环图旋转和方向。
    # theta_offset 控制第一个扇区从哪里开始；theta_direction=-1 表示顺时针绘制。
    inset.set_theta_offset(np.deg2rad(-120))
    inset.set_theta_direction(-1)
    inset.set_axis_off()

    # 环形小图的几何参数。
    # inner_bottom：圆心到中间环内边界的距离，越小中间环越靠近圆心。
    # inner_height：中间环厚度，越小中间环越薄。
    # outer_bottom：外环起始半径；设为 inner_bottom + inner_height 可以去掉两环之间的空隙。
    # max_outer_height：高数量离子额外增加的外环厚度。
    # min_outer_height：低数量离子的外环基础厚度，避免小扇区太细看不见。
    inner_bottom = 0.2
    inner_height = 0.3
    outer_bottom = inner_bottom + inner_height
    max_outer_height = 0.42
    min_outer_height = 0.22

    inner_values = [counts["Li"] + counts["Mg"], other_count]
    inner_colors = [with_alpha("#859BFF", COLOR_ALPHA), with_alpha("#FFC5C2", COLOR_ALPHA)]
    inner_widths = np.asarray(inner_values, dtype=float) / total * 2.0 * np.pi
    inner_starts = np.r_[0.0, np.cumsum(inner_widths)[:-1]]
    inset.bar(
        inner_starts + inner_widths / 2.0,
        [inner_height] * len(inner_values),
        width=inner_widths,
        bottom=inner_bottom,
        color=inner_colors,
        edgecolor="black",
        linewidth=0.45,
        align="center",
    )

    color_lookup = {ion: PAPER_COLORS[idx % len(PAPER_COLORS)] for idx, ion in enumerate(ions)}
    outer_values = [counts[ion] for ion in ions]
    outer_colors = [with_alpha(color_lookup[ion], COLOR_ALPHA) for ion in ions]
    outer_widths = np.asarray(outer_values, dtype=float) / total * 2.0 * np.pi
    outer_starts = np.r_[0.0, np.cumsum(outer_widths)[:-1]]
    max_count = max(outer_values)

    # 可变厚度外环：扇区角度表示数量占比，径向厚度也随离子数量增加。
    # 这样能在环形布局里加入类似柱状图的强调效果。
    outer_heights = [min_outer_height + max_outer_height * (value / max_count) for value in outer_values]
    inset.bar(
        outer_starts + outer_widths / 2.0,
        outer_heights,
        width=outer_widths,
        bottom=outer_bottom,
        color=outer_colors,
        edgecolor="black",
        linewidth=0.45,
        align="center",
    )

    # 手动绘制外侧黑色轮廓线，因为可变厚度外环的外边界是分段阶梯形。
    theta_line = np.linspace(0, 2.0 * np.pi, 720)
    outer_profile = np.full_like(theta_line, outer_bottom)
    for start, width, height in zip(outer_starts, outer_widths, outer_heights):
        end = start + width
        mask = (theta_line >= start) & (theta_line <= end)
        outer_profile[mask] = outer_bottom + height
    inset.plot(theta_line, outer_profile, color="black", linewidth=0.8)

    li_mg_pct = (counts["Li"] + counts["Mg"]) / total * 100.0
    inset.text(
        0.5,
        0.15,
        f"{li_mg_pct:.1f}%\nLi + Mg",
        ha="center",
        va="top",
        fontsize=8.5,
        color="black",
        transform=inset.transAxes,
        clip_on=False,
    )

    # 外环标签和指引线的手动微调参数。
    # 每个值是 (theta_offset, radius_offset)：
    # - theta_offset：沿环形方向移动标签，单位是弧度。
    # - radius_offset：沿半径方向移动标签，正数更远离圆心，负数更靠近圆心。
    # 下面实际只显示 Li 和 Mg；其他离子的参数先保留，后续需要显示时可以直接用。
    label_offsets = {
        "Li": (0.05, 0.06),
        "Mg": (0.05, 0.06),
        "Ca": (-0.05, 0.00),
        "Na": (-0.10, 0.05),
        "Zn": (-0.18, 0.10),
        "K": (-0.25, 0.18),
        "Y": (-0.30, 0.28),
        "Al": (-0.22, 0.36),
        "Rb": (-0.12, 0.44),
        "Cs": (0.02, 0.48),
    }
    for theta, width, height, ion in zip(outer_starts + outer_widths / 2.0, outer_widths, outer_heights, ions):
        # 为了保持小图干净，目前只标注占比最高的 Li 和 Mg。
        # 如果需要显示其他离子，删除或修改这个条件即可。
        if ion not in {"Li", "Mg"}:
            continue
        label_radius = outer_bottom + height + 0.22
        dx, dy = label_offsets.get(ion, (0.0, 0.0))
        inset.annotate(
            ion,
            xy=(theta, outer_bottom + height),
            xytext=(theta + dx, label_radius + dy),
            ha="center",
            va="center",
            fontsize=6.8,
            color="black",
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.45, "shrinkA": 0, "shrinkB": 0},
        )

    # 小图的径向显示范围。如果指引线或标签被裁掉，可以增大最后的 padding。
    inset.set_ylim(0, outer_bottom + max_outer_height + 0.55)


def main() -> None:
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = load_counts(DATA_PATH)
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    ions = [ion for ion, _ in ordered]
    values = [value for _, value in ordered]

    # 整张图的尺寸，单位是英寸；减小 width 可以让论文图更紧凑。
    fig, ax = plt.subplots(figsize=(5.8, 4.1), constrained_layout=True)
    colors = [with_alpha(color, COLOR_ALPHA) for color in PAPER_COLORS[: len(ions)]]
    bars = ax.barh(ions, values, color=colors, edgecolor="black", linewidth=0.7)
    ax.invert_yaxis()

    xmax = max(values) * 1.08
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Number of endpoint reaction pairs")
    ax.set_ylabel("Working ion")
    ax.set_title("Distribution of endpoint reaction pairs across working ions", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("black")
    ax.spines["bottom"].set_color("black")
    ax.tick_params(axis="both", colors="black")

    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value}",
            va="center",
            ha="left",
            color="black",
            fontsize=9,
        )

    add_share_sunburst(ax, counts)

    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"fig2_working_ion_distribution.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

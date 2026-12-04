"""图5 电压决策评估工作流重排脚本。

横向三段式布局：严格测试对 -> 两条预测路线并列 -> 电压决策 -> 筛选可靠性。
正交折线连接，底部注释条与流程框留间隙。输出 PNG（300 dpi）与同名 SVG 矢量源。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_STEM = "fig5_voltage_decision_workflow"

# 配色：与原图保持一致的蓝 / 绿 / 粉三色边框
BLUE = "#2F6FE0"
GREEN = "#3FA34D"
PINK = "#E874B2"
ARROW = "#8A8F99"
TITLE = "#2B2F36"
SUB = "#4A4F57"
NOTE_BG = "#F2F3F5"
NOTE_TEXT = "#3A3F47"

FIG_W, FIG_H = 16.0, 5.8
BOX_W, BOX_H = 3.15, 1.3

# 各框中心坐标
C1 = (2.15, 3.15)
C2_TOP = (6.35, 4.35)
C2_BOT = (6.35, 1.95)
C3 = (10.55, 3.15)
C4 = (14.15, 3.15)

# 分叉 / 汇合竖线位置
SPLIT_X = 3.95
MERGE_X = 8.50


def draw_box(ax, center, title, subtitle, edge_color) -> None:
    x, y = center
    box = FancyBboxPatch(
        (x - BOX_W / 2, y - BOX_H / 2),
        BOX_W,
        BOX_H,
        boxstyle="round,pad=0.03,rounding_size=0.18",
        linewidth=2.2,
        edgecolor=edge_color,
        facecolor="white",
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x,
        y + 0.20,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color=TITLE,
        zorder=3,
    )
    ax.text(
        x,
        y - 0.26,
        subtitle,
        ha="center",
        va="center",
        fontsize=10,
        color=SUB,
        zorder=3,
    )


def line(ax, start, end) -> None:
    ax.plot(
        [start[0], end[0]],
        [start[1], end[1]],
        color=ARROW,
        linewidth=1.8,
        zorder=1,
    )


def arrow(ax, start, end) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=1.8,
        color=ARROW,
        zorder=1,
    )
    ax.add_patch(patch)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # 五个流程框
    draw_box(ax, C1, "Strict test pairs", "S_ch, S_dis, A, V_true", BLUE)
    draw_box(ax, C2_TOP, "Formula-only", "Pretrained energy + physics formula", GREEN)
    draw_box(ax, C2_BOT, "PBERA hybrid", "V_formula + residual", PINK)
    draw_box(ax, C3, "Voltage decisions", "V ≥ T;  L ≤ V ≤ U", BLUE)
    draw_box(ax, C4, "Screening reliability", "F1, BAcc, false-high-voltage", GREEN)

    c1_right = C1[0] + BOX_W / 2
    c2_left = C2_TOP[0] - BOX_W / 2
    c2_right = C2_TOP[0] + BOX_W / 2
    c3_left = C3[0] - BOX_W / 2
    c3_right = C3[0] + BOX_W / 2
    c4_left = C4[0] - BOX_W / 2

    # 分叉：输入 -> 竖线 -> 两条路线
    line(ax, (c1_right, C1[1]), (SPLIT_X, C1[1]))
    line(ax, (SPLIT_X, C2_BOT[1]), (SPLIT_X, C2_TOP[1]))
    arrow(ax, (SPLIT_X, C2_TOP[1]), (c2_left, C2_TOP[1]))
    arrow(ax, (SPLIT_X, C2_BOT[1]), (c2_left, C2_BOT[1]))

    # 汇合：两条路线 -> 竖线 -> 决策
    line(ax, (c2_right, C2_TOP[1]), (MERGE_X, C2_TOP[1]))
    line(ax, (c2_right, C2_BOT[1]), (MERGE_X, C2_BOT[1]))
    line(ax, (MERGE_X, C2_BOT[1]), (MERGE_X, C2_TOP[1]))
    arrow(ax, (MERGE_X, C3[1]), (c3_left, C3[1]))

    # 决策 -> 可靠性评估
    arrow(ax, (c3_right, C3[1]), (c4_left, C4[1]))

    # 底部注释条
    note = FancyBboxPatch(
        (1.1, 0.22),
        13.8,
        0.92,
        boxstyle="round,pad=0.03,rounding_size=0.15",
        linewidth=0,
        facecolor=NOTE_BG,
        zorder=1,
    )
    ax.add_patch(note)
    ax.text(
        8.0,
        0.84,
        "Main comparison: PBERA hybrid vs. formula-only pretrained-energy route.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=NOTE_TEXT,
    )
    ax.text(
        8.0,
        0.48,
        "Direct route is retained only as a formula-free auxiliary reference.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=NOTE_TEXT,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{OUT_STEM}.png"
    svg = OUT_DIR / f"{OUT_STEM}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved: {png}")
    print(f"saved: {svg}")


if __name__ == "__main__":
    main()

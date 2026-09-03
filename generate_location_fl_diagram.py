#!/usr/bin/env python3
"""
Publication-quality architecture & training-flow diagram for:
  Mobility-Aware Location-Specific Federated Learning
  with Proactive Inter-City Model Handoff

Generates:
  outputs/location_fl_training_flow.svg
  outputs/location_fl_training_flow.png  (>= 300 DPI)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
SVG_PATH = OUT_DIR / "location_fl_training_flow.svg"
PNG_PATH = OUT_DIR / "location_fl_training_flow.png"

# ---------------------------------------------------------------------------
# Canvas: true 16:9 coordinate space (width 16, height 9)
# ---------------------------------------------------------------------------
W, H = 16.0, 9.0
FIG_W, FIG_H = 16.0, 9.0

# Colours (muted, publication-safe)
C_BG = "#F7F8FA"
C_NAVY = "#1A2332"
C_BLUE = "#2F6FED"
C_BLUE_LT = "#D6E4FF"
C_BLUE_MID = "#4A7FD4"
C_GREEN = "#2E8B57"
C_GREEN_LT = "#E6F4EC"
C_PURPLE = "#6B4C9A"
C_PURPLE_LT = "#EFE8F7"
C_PURPLE_MID = "#8B6BB5"
C_ORANGE = "#D97706"
C_ORANGE_LT = "#FEF3C7"
C_CYAN = "#0E8A9A"
C_CYAN_LT = "#D5F0F4"
C_GREY = "#6B7280"
C_GREY_LT = "#E5E7EB"
C_GREY_BOX = "#F3F4F6"
C_RED = "#C0392B"
C_WHITE = "#FFFFFF"
C_GOLD = "#B45309"
C_GOLD_LT = "#FFF7ED"
C_ROAD = "#6B7280"
C_ROAD_DK = "#374151"

# Named layout regions (x, y, w, h) in 16x9 space
CHENNAI = dict(x=0.25, y=3.05, w=4.55, h=3.55)
CORRIDOR = dict(x=5.00, y=3.05, w=5.95, h=3.55)
BENGALURU = dict(x=11.15, y=3.05, w=4.55, h=3.55)

CLOUD = dict(cx=8.0, cy=7.85, w=6.8, h=0.95)
CHENNAI_HUB = dict(cx=2.95, cy=5.90)
BLR_HUB = dict(cx=13.45, cy=5.90)
CAR_CHN = dict(cx=1.40, cy=3.85)
CAR_MID = dict(cx=8.05, cy=4.15)
CAR_BLR = dict(cx=12.40, cy=3.85)


# ===========================================================================
# Helpers
# ===========================================================================

def draw_rounded_box(
    ax,
    x,
    y,
    w,
    h,
    *,
    facecolor=C_WHITE,
    edgecolor=C_NAVY,
    linewidth=1.2,
    radius=0.12,
    alpha=1.0,
    zorder=2,
    linestyle="-",
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=alpha,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_city_zone(ax, x, y, w, h, title, facecolor, edgecolor):
    draw_rounded_box(
        ax, x, y, w, h,
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=1.8, radius=0.18, zorder=1,
    )
    banner_h = 0.32
    draw_rounded_box(
        ax, x + 0.12, y + h - banner_h - 0.10, w - 0.24, banner_h,
        facecolor=edgecolor, edgecolor=edgecolor,
        linewidth=0.5, radius=0.08, zorder=3,
    )
    ax.text(
        x + w / 2, y + h - banner_h / 2 - 0.10, title,
        ha="center", va="center", fontsize=10, fontweight="bold",
        color=C_WHITE, zorder=4, fontfamily="DejaVu Sans",
    )


def draw_cloud(ax, cx, cy, w, h, facecolor=C_BLUE_LT, edgecolor=C_BLUE, zorder=3):
    parts = [
        (cx - 0.22 * w, cy - 0.05 * h, 0.42 * w, 0.78 * h),
        (cx + 0.18 * w, cy - 0.08 * h, 0.44 * w, 0.80 * h),
        (cx, cy + 0.10 * h, 0.52 * w, 0.85 * h),
        (cx - 0.06 * w, cy - 0.18 * h, 0.58 * w, 0.60 * h),
        (cx + 0.28 * w, cy + 0.02 * h, 0.34 * w, 0.65 * h),
        (cx - 0.30 * w, cy + 0.02 * h, 0.34 * w, 0.65 * h),
    ]
    for ex, ey, ew, eh in parts:
        ax.add_patch(
            Ellipse(
                (ex, ey), ew, eh,
                facecolor=facecolor, edgecolor=edgecolor,
                linewidth=1.4, zorder=zorder,
            )
        )


def draw_car(
    ax, cx, cy, *, scale=1.0, body_color="#2563EB",
    facing="right", zorder=6, label=None, label_color=C_NAVY,
):
    """Programmatic car: body, roof, wheels, windows."""
    s = 0.22 * scale
    direction = 1 if facing == "right" else -1

    ax.add_patch(
        FancyBboxPatch(
            (cx - 1.55 * s, cy - 0.50 * s), 3.1 * s, 1.05 * s,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=body_color, edgecolor=C_NAVY, linewidth=0.9, zorder=zorder,
        )
    )

    if facing == "right":
        roof_xy = [
            (cx - 0.65 * s, cy + 0.50 * s),
            (cx - 0.15 * s, cy + 1.20 * s),
            (cx + 0.80 * s, cy + 1.20 * s),
            (cx + 1.20 * s, cy + 0.50 * s),
        ]
        wins = [
            [(cx - 0.40 * s, cy + 0.55 * s), (cx - 0.08 * s, cy + 1.05 * s),
             (cx + 0.22 * s, cy + 1.05 * s), (cx + 0.22 * s, cy + 0.55 * s)],
            [(cx + 0.32 * s, cy + 0.55 * s), (cx + 0.32 * s, cy + 1.05 * s),
             (cx + 0.70 * s, cy + 1.05 * s), (cx + 1.00 * s, cy + 0.55 * s)],
        ]
    else:
        roof_xy = [
            (cx + 0.65 * s, cy + 0.50 * s),
            (cx + 0.15 * s, cy + 1.20 * s),
            (cx - 0.80 * s, cy + 1.20 * s),
            (cx - 1.20 * s, cy + 0.50 * s),
        ]
        wins = [
            [(cx + 0.40 * s, cy + 0.55 * s), (cx + 0.08 * s, cy + 1.05 * s),
             (cx - 0.22 * s, cy + 1.05 * s), (cx - 0.22 * s, cy + 0.55 * s)],
            [(cx - 0.32 * s, cy + 0.55 * s), (cx - 0.32 * s, cy + 1.05 * s),
             (cx - 0.70 * s, cy + 1.05 * s), (cx - 1.00 * s, cy + 0.55 * s)],
        ]

    ax.add_patch(Polygon(roof_xy, closed=True, facecolor=body_color, edgecolor=C_NAVY, linewidth=0.9, zorder=zorder + 1))
    for wxy in wins:
        ax.add_patch(Polygon(wxy, closed=True, facecolor="#BFDBFE", edgecolor=C_NAVY, linewidth=0.5, zorder=zorder + 2))

    for wx in (cx - 0.90 * s, cx + 0.90 * s):
        ax.add_patch(Circle((wx, cy - 0.50 * s), 0.36 * s, facecolor="#111827", edgecolor=C_NAVY, linewidth=0.6, zorder=zorder + 3))
        ax.add_patch(Circle((wx, cy - 0.50 * s), 0.13 * s, facecolor="#D1D5DB", edgecolor="none", zorder=zorder + 4))

    ax.add_patch(
        Circle(
            (cx + direction * 1.40 * s, cy - 0.02 * s), 0.11 * s,
            facecolor="#FDE68A", edgecolor=C_NAVY, linewidth=0.4, zorder=zorder + 2,
        )
    )

    if label:
        ax.text(
            cx, cy - 1.45 * s, label,
            ha="center", va="top", fontsize=7.5, fontweight="bold",
            color=label_color, zorder=zorder + 5, fontfamily="DejaVu Sans",
        )


def draw_toll_gate(
    ax, cx, cy, *, label, body=None, w=2.2, h=1.05,
    facecolor=C_CYAN_LT, edgecolor=C_CYAN, zorder=5,
):
    """Roadside aggregation / handoff node with toll-bar motif."""
    x, y = cx - w / 2, cy - h / 2
    draw_rounded_box(
        ax, x, y, w, h,
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=1.5, radius=0.10, zorder=zorder,
    )
    # Pillars + striped bar near top of node
    pw = 0.07
    bar_y = cy + h * 0.28
    ax.add_patch(Rectangle((cx - w * 0.38, bar_y), pw, h * 0.18, facecolor=edgecolor, edgecolor="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((cx + w * 0.38 - pw, bar_y), pw, h * 0.18, facecolor=edgecolor, edgecolor="none", zorder=zorder + 1))
    ax.add_patch(Rectangle((cx - w * 0.38, bar_y + h * 0.16), w * 0.76, 0.045, facecolor=edgecolor, edgecolor="none", zorder=zorder + 1))
    for i, col in enumerate([C_GOLD, C_NAVY, C_GOLD, C_NAVY]):
        ax.add_patch(
            Rectangle(
                (cx - w * 0.28 + i * (w * 0.135), bar_y + h * 0.05),
                w * 0.12, 0.06, facecolor=col, edgecolor="none", zorder=zorder + 2,
            )
        )
    title_y = cy + (0.08 if body else -0.02)
    ax.text(
        cx, title_y, label,
        ha="center", va="center", fontsize=6.5, fontweight="bold",
        color=edgecolor, zorder=zorder + 3, fontfamily="DejaVu Sans", linespacing=1.15,
    )
    if body:
        ax.text(
            cx, cy - h * 0.28, body,
            ha="center", va="center", fontsize=5.6, color=C_NAVY,
            zorder=zorder + 3, fontfamily="DejaVu Sans", linespacing=1.2,
        )


def draw_arrow(
    ax, start, end, *, color=C_NAVY, lw=1.4, style="-",
    connectionstyle="arc3,rad=0", mutation_scale=14, zorder=7, arrowstyle="-|>",
):
    ax.add_patch(
        FancyArrowPatch(
            start, end,
            arrowstyle=arrowstyle, mutation_scale=mutation_scale,
            linewidth=lw, color=color, linestyle=style,
            connectionstyle=connectionstyle, zorder=zorder,
        )
    )


def draw_bidirectional_arrow(ax, start, end, *, color=C_BLUE, lw=1.2, style="--", zorder=7, rad=0.08):
    draw_arrow(
        ax, start, end, color=color, lw=lw, style=style,
        mutation_scale=11, zorder=zorder, arrowstyle="<|-|>",
        connectionstyle=f"arc3,rad={rad}",
    )


def draw_numbered_step(ax, x, y, num, *, color=C_ORANGE, radius=0.14, zorder=10):
    ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor=C_NAVY, linewidth=0.8, zorder=zorder))
    ax.text(
        x, y, str(num), ha="center", va="center", fontsize=7.5,
        fontweight="bold", color=C_WHITE, zorder=zorder + 1, fontfamily="DejaVu Sans",
    )


def draw_crossed_arrow(ax, start, end, *, color=C_RED, lw=1.5, zorder=8, cross_offset=(0.0, 0.0)):
    draw_arrow(ax, start, end, color=color, lw=lw, mutation_scale=12, zorder=zorder)
    mx = (start[0] + end[0]) / 2 + cross_offset[0]
    my = (start[1] + end[1]) / 2 + cross_offset[1]
    d = 0.12
    ax.plot([mx - d, mx + d], [my - d, my + d], color=color, lw=2.2, zorder=zorder + 1, solid_capstyle="round")
    ax.plot([mx - d, mx + d], [my + d, my - d], color=color, lw=2.2, zorder=zorder + 1, solid_capstyle="round")


def draw_local_training_loop(ax, cx, cy, *, radius=0.42, color=C_ORANGE, zorder=5):
    theta = np.linspace(0.40 * np.pi, 2.20 * np.pi, 90)
    xs = cx + radius * np.cos(theta)
    ys = cy + radius * 0.75 * np.sin(theta)
    ax.plot(xs, ys, color=color, lw=1.9, zorder=zorder)
    ax.annotate(
        "",
        xy=(xs[-1], ys[-1]),
        xytext=(xs[-6], ys[-6]),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.9, mutation_scale=11),
        zorder=zorder + 1,
    )


def txt(ax, x, y, s, *, fs=6.5, c=C_NAVY, ha="left", va="top", weight="normal", style="normal", z=9, ls=1.2):
    ax.text(
        x, y, s, ha=ha, va=va, fontsize=fs, color=c, fontweight=weight,
        fontstyle=style, zorder=z, fontfamily="DejaVu Sans", linespacing=ls,
    )


# ===========================================================================
# Build
# ===========================================================================

def build_diagram():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": C_BG,
        "savefig.facecolor": C_BG,
        "text.color": C_NAVY,
    })

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=120)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)

    # ------------------------------------------------------------------ Title
    ax.text(
        8.0, 8.85,
        "Mobility-Aware Location-Specific Federated Learning",
        ha="center", va="center", fontsize=15, fontweight="bold",
        color=C_NAVY, zorder=20, fontfamily="DejaVu Sans",
    )
    ax.text(
        8.0, 8.52,
        "with Proactive Inter-City Model Handoff   ·   θ_vehicle = θ_global + a_city",
        ha="center", va="center", fontsize=9, color=C_GREY, style="italic",
        zorder=20, fontfamily="DejaVu Sans",
    )

    # ----------------------------------------------------------- Equation box
    draw_rounded_box(ax, 0.25, 7.55, 3.15, 0.72, facecolor=C_WHITE, edgecolor=C_BLUE, linewidth=1.1, radius=0.08, zorder=4)
    txt(ax, 1.825, 7.91, "θ_vehicle = θG + a_city", fs=8, c=C_BLUE, ha="center", va="center", weight="bold")
    txt(ax, 1.825, 7.68, "θG: road backbone   ·   a_city: adapter", fs=6.2, c=C_NAVY, ha="center", va="center")

    # -------------------------------------------------------------- Top cloud
    cx, cy = CLOUD["cx"], CLOUD["cy"]
    draw_cloud(ax, cx, cy, CLOUD["w"], CLOUD["h"], facecolor=C_BLUE_LT, edgecolor=C_BLUE, zorder=3)
    txt(ax, cx, cy + 0.22, "Federated Model Registry / Inter-Hub Coordination",
        fs=9, c=C_BLUE, ha="center", va="center", weight="bold")
    txt(ax, cx, cy - 0.02, "Global backbone:  θG      ·      City adapters:  aCHN, aBLR, …",
        fs=7.2, c=C_NAVY, ha="center", va="center")
    txt(ax, cx, cy - 0.26, "Receives model updates only — no raw road data",
        fs=6.5, c=C_GREY, ha="center", va="center", style="italic")

    # ------------------------------------------------------------- City zones
    draw_city_zone(ax, **CHENNAI, title="CITY A: CHENNAI", facecolor=C_GREEN_LT, edgecolor=C_GREEN)
    draw_city_zone(ax, **BENGALURU, title="CITY B: BENGALURU", facecolor=C_PURPLE_LT, edgecolor=C_PURPLE)

    draw_rounded_box(
        ax, CORRIDOR["x"], CORRIDOR["y"], CORRIDOR["w"], CORRIDOR["h"],
        facecolor="#F0F2F5", edgecolor=C_GREY, linewidth=1.2,
        radius=0.18, zorder=1, linestyle="--",
    )
    txt(
        ax, CORRIDOR["x"] + CORRIDOR["w"] / 2, CORRIDOR["y"] + CORRIDOR["h"] - 0.22,
        "INTER-CITY TRANSITION CORRIDOR",
        fs=8.5, c=C_GREY, ha="center", va="center", weight="bold",
    )

    # Highway
    road_y, road_h = 4.20, 0.48
    ax.add_patch(
        FancyBboxPatch(
            (CORRIDOR["x"] + 0.18, road_y - road_h / 2), CORRIDOR["w"] - 0.36, road_h,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=C_ROAD, edgecolor=C_ROAD_DK, linewidth=1.0, zorder=2,
        )
    )
    for lx in np.linspace(CORRIDOR["x"] + 0.45, CORRIDOR["x"] + CORRIDOR["w"] - 0.70, 9):
        ax.add_patch(Rectangle((lx, road_y - 0.035), 0.32, 0.07, facecolor="#FDE68A", edgecolor="none", zorder=3))

    txt(
        ax, CORRIDOR["x"] + CORRIDOR["w"] / 2, road_y + 0.42,
        "Predicted route: Chennai  →  Bengaluru",
        fs=8, c=C_NAVY, ha="center", va="bottom", weight="bold",
    )

    # ============================================================== CHENNAI
    draw_toll_gate(
        ax, CHENNAI_HUB["cx"], CHENNAI_HUB["cy"],
        label="Chennai Edge Aggregation\nand Handoff Node",
        body="Stores: θG + aCHN\nAggregates: aCHN(t+1) ← regional updates",
        w=2.70, h=1.25, facecolor=C_CYAN_LT, edgecolor=C_CYAN,
    )

    # Private data — right side of city, clear of car
    dx, dy, dw, dh = 2.85, 3.22, 1.70, 0.95
    draw_rounded_box(ax, dx, dy, dw, dh, facecolor=C_GREY_BOX, edgecolor=C_GREY, linewidth=1.2, radius=0.10, zorder=4)
    txt(ax, dx + dw / 2, dy + dh - 0.08, "Local observations", fs=6.3, c=C_GREY, ha="center", va="top", weight="bold")
    txt(ax, dx + dw / 2, dy + dh - 0.30, "• monsoon\n• traffic\n• road damage", fs=5.8, c=C_GREY, ha="center", va="top")
    txt(ax, dx + dw / 2, dy + 0.07, "(private · on-vehicle)", fs=5.0, c=C_GREY, ha="center", va="bottom", style="italic")

    draw_car(ax, CAR_CHN["cx"], CAR_CHN["cy"], scale=1.10, body_color="#EA580C",
             facing="right", label="Vehicle i", label_color=C_ORANGE)
    draw_local_training_loop(ax, CAR_CHN["cx"], CAR_CHN["cy"] + 0.05, radius=0.45, color=C_ORANGE)

    # Step 1 — left of car
    draw_numbered_step(ax, 0.52, 4.55, 1, color=C_ORANGE)
    txt(ax, 0.68, 4.72, "1. Local training\non private data\nΔθi,CHN(t)", fs=6.0, c=C_ORANGE, ha="left", va="bottom", weight="bold")

    # Step 2 download (green): hub → car — label on LEFT, clear of hub
    draw_arrow(
        ax,
        (CHENNAI_HUB["cx"] - 1.15, CHENNAI_HUB["cy"] - 0.65),
        (CAR_CHN["cx"] + 0.10, CAR_CHN["cy"] + 0.38),
        color=C_GREEN, lw=1.6, connectionstyle="arc3,rad=0.32", mutation_scale=13,
    )
    draw_numbered_step(ax, 0.95, 5.05, 2, color=C_GREEN)
    txt(ax, 1.12, 5.18, "2. Download current-city\nmodel  θG + aCHN(t)", fs=5.8, c=C_GREEN, ha="left", va="bottom", weight="bold")

    # Step 3 upload (blue): car → hub — label near mid-right under hub
    draw_arrow(
        ax,
        (CAR_CHN["cx"] + 0.42, CAR_CHN["cy"] + 0.28),
        (CHENNAI_HUB["cx"] - 0.55, CHENNAI_HUB["cy"] - 0.65),
        color=C_BLUE, lw=1.6, connectionstyle="arc3,rad=-0.42", mutation_scale=13,
    )
    draw_numbered_step(ax, 2.15, 4.42, 3, color=C_BLUE)
    txt(ax, 2.32, 4.32, "3. Upload model update +\ncontext metadata\nΔθi, n, freshness", fs=5.6, c=C_BLUE, ha="left", va="top", weight="bold")

    # Red: raw never uploaded — routed to RIGHT of hub, X in open space
    draw_crossed_arrow(
        ax,
        (dx + dw * 0.85, dy + dh),
        (CHENNAI_HUB["cx"] + 1.20, CHENNAI_HUB["cy"] - 0.15),
        color=C_RED, lw=1.35, cross_offset=(0.15, -0.05),
    )
    txt(ax, 4.40, 4.85, "Raw images\nnever uploaded", fs=5.6, c=C_RED, ha="center", va="bottom", weight="bold")

    # Hub ↔ registry
    draw_bidirectional_arrow(
        ax,
        (CHENNAI_HUB["cx"] + 0.40, CHENNAI_HUB["cy"] + 0.65),
        (cx - 2.10, cy - 0.45),
        color=C_BLUE, lw=1.2, style="--", rad=0.12,
    )

    # ============================================================= CORRIDOR
    handoff_cx, handoff_cy = 5.55, 5.35
    draw_toll_gate(
        ax, handoff_cx, handoff_cy,
        label="Mobility-triggered\nhandoff point",
        w=1.85, h=0.72, facecolor="#FFF1E6", edgecolor=C_GOLD,
    )

    draw_car(ax, CAR_MID["cx"], CAR_MID["cy"], scale=1.25, body_color="#1D4ED8",
             facing="right", label="En-route vehicle", label_color=C_BLUE)

    # Destination model ready
    draw_rounded_box(ax, 8.85, 4.70, 1.75, 0.55, facecolor=C_PURPLE_LT, edgecolor=C_PURPLE, linewidth=1.4, radius=0.08, zorder=6)
    txt(ax, 9.725, 4.97, "Destination model ready\nθG + aBLR", fs=6.2, c=C_PURPLE, ha="center", va="center", weight="bold")

    draw_numbered_step(ax, 5.55, 6.15, 4, color=C_GOLD)
    txt(ax, 5.75, 6.15, "4. Destination detected", fs=6.5, c=C_GOLD, ha="left", va="center", weight="bold")

    draw_numbered_step(ax, 5.55, 6.50, 5, color=C_PURPLE)
    txt(ax, 5.75, 6.50, "5. Prefetch Bengaluru model", fs=6.5, c=C_PURPLE, ha="left", va="center", weight="bold")

    # Purple handoff path: BLR hub → near registry → travelling car
    draw_arrow(
        ax,
        (BLR_HUB["cx"] - 0.70, BLR_HUB["cy"] + 0.55),
        (cx + 2.20, cy - 0.45),
        color=C_PURPLE, lw=1.35, connectionstyle="arc3,rad=-0.12", mutation_scale=11, zorder=6,
    )
    draw_arrow(
        ax,
        (cx + 0.40, cy - 0.50),
        (CAR_MID["cx"] + 0.55, CAR_MID["cy"] + 0.40),
        color=C_PURPLE, lw=1.7, connectionstyle="arc3,rad=0.22", mutation_scale=14, zorder=7,
    )
    txt(ax, 7.55, 5.55, "Push θG + aBLR\nbefore city entry", fs=6.5, c=C_PURPLE, ha="center", va="bottom", weight="bold")

    # Without / Proposed callout
    draw_rounded_box(ax, 5.25, 3.20, 5.45, 0.72, facecolor=C_WHITE, edgecolor=C_NAVY, linewidth=1.15, radius=0.10, zorder=5)
    txt(ax, 5.40, 3.78, "Without handoff:   arrive → collect data → retrain → adapt",
        fs=6.0, c=C_RED, ha="left", va="top", weight="bold")
    txt(ax, 5.40, 3.52, "Proposed:   predict destination → prefetch → arrive ready",
        fs=6.0, c=C_GREEN, ha="left", va="top", weight="bold")
    txt(ax, 7.975, 3.28, "→ reduces cold-start adaptation delay",
        fs=5.8, c=C_NAVY, ha="center", va="bottom", style="italic")

    # ============================================================ BENGALURU
    draw_toll_gate(
        ax, BLR_HUB["cx"], BLR_HUB["cy"],
        label="Bengaluru Edge Aggregation\nand Handoff Node",
        body="Stores: θG + aBLR\nAggregates: aBLR(t+1) ← Bengaluru updates",
        w=2.70, h=1.25, facecolor=C_CYAN_LT, edgecolor=C_CYAN,
    )

    draw_car(ax, CAR_BLR["cx"], CAR_BLR["cy"], scale=1.10, body_color="#7C3AED",
             facing="right", label="Arrived · θG + aBLR", label_color=C_PURPLE)

    draw_numbered_step(ax, 11.40, 4.55, 6, color=C_PURPLE)
    txt(ax, 11.58, 4.70, "6. Immediate Bengaluru-\naware inference", fs=6.0, c=C_PURPLE, ha="left", va="bottom", weight="bold")

    draw_local_training_loop(ax, CAR_BLR["cx"] + 0.75, CAR_BLR["cy"] + 0.08, radius=0.36, color=C_ORANGE)
    draw_numbered_step(ax, 13.55, 3.55, 7, color=C_ORANGE)
    txt(ax, 13.72, 3.55, "7. Continue local adaptation\nusing Bengaluru observations",
        fs=5.6, c=C_ORANGE, ha="left", va="center", weight="bold")

    draw_arrow(
        ax,
        (CAR_BLR["cx"] + 0.45, CAR_BLR["cy"] + 0.30),
        (BLR_HUB["cx"] - 0.40, BLR_HUB["cy"] - 0.65),
        color=C_BLUE, lw=1.5, connectionstyle="arc3,rad=-0.28", mutation_scale=12,
    )
    txt(ax, 13.10, 4.65, "Upload Δθi,BLR(t+1)", fs=5.8, c=C_BLUE, ha="center", va="bottom", weight="bold")

    draw_bidirectional_arrow(
        ax,
        (BLR_HUB["cx"] - 0.40, BLR_HUB["cy"] + 0.65),
        (cx + 2.10, cy - 0.45),
        color=C_BLUE, lw=1.2, style="--", rad=-0.12,
    )

    txt(
        ax, cx, cy - 0.58,
        "Periodic model-summary synchronization   (hubs remain responsible for local aggregation)",
        fs=6.5, c=C_BLUE, ha="center", va="top", style="italic",
    )

    # ============================================================== Timeline
    tl_y = 2.55
    ax.plot([0.55, 10.40], [tl_y, tl_y], color=C_NAVY, lw=1.6, zorder=4, solid_capstyle="round")
    txt(ax, 0.55, tl_y + 0.38, "MODEL-TRAINING TIMELINE", fs=8, c=C_NAVY, ha="left", va="bottom", weight="bold")
    txt(ax, 10.40, tl_y + 0.28, "Circles 1–7 match diagram steps", fs=5.8, c=C_GREY, ha="right", va="bottom", style="italic")

    phases = [
        ("A", "Initial deployment\nGlobal backbone θG", C_BLUE, 0.95),
        ("B", "Inside Chennai\nTrain Δθi,CHN", C_ORANGE, 2.55),
        ("C", "At Chennai hub\nAggregate aCHN", C_CYAN, 4.20),
        ("D", "Before transition\nPredict & prefetch aBLR", C_PURPLE, 5.95),
        ("E", "Inside Bengaluru\nUse θG + aBLR", C_PURPLE_MID, 7.70),
        ("F", "New observations\nTrain Δθi,BLR → aBLR", C_ORANGE, 9.50),
    ]
    for letter, label, col, px in phases:
        ax.add_patch(Circle((px, tl_y), 0.16, facecolor=col, edgecolor=C_NAVY, linewidth=0.8, zorder=6))
        ax.text(px, tl_y, letter, ha="center", va="center", fontsize=7, fontweight="bold",
                color=C_WHITE, zorder=7, fontfamily="DejaVu Sans")
        txt(ax, px, tl_y - 0.22, label, fs=5.6, c=C_NAVY, ha="center", va="top")

    # ========================================================= Arrow legend
    lx, ly, lw_, lh = 0.25, 0.95, 5.55, 0.95
    draw_rounded_box(ax, lx, ly, lw_, lh, facecolor=C_WHITE, edgecolor=C_NAVY, linewidth=1.0, radius=0.10, zorder=4)
    txt(ax, lx + 0.12, ly + lh - 0.12, "ARROW SEMANTICS", fs=7, c=C_NAVY, ha="left", va="top", weight="bold")

    legend_items = [
        (C_ORANGE, "-", "Local model training"),
        (C_GREEN, "-", "Current-city model download"),
        (C_BLUE, "-", "Model update upload"),
        (C_BLUE, "--", "Hub / global model sync"),
        (C_PURPLE, "-", "Destination-model handoff"),
        (C_RED, "x", "Prohibited raw-data transfer"),
    ]
    for i, (col, style, lab) in enumerate(legend_items):
        row, col_i = divmod(i, 2)
        px = lx + 0.20 + col_i * 2.70
        py = ly + lh - 0.35 - row * 0.25
        if style == "x":
            ax.plot([px, px + 0.38], [py, py], color=col, lw=1.5, zorder=5)
            ax.plot([px + 0.08, px + 0.30], [py - 0.08, py + 0.08], color=col, lw=1.4, zorder=6)
            ax.plot([px + 0.08, px + 0.30], [py + 0.08, py - 0.08], color=col, lw=1.4, zorder=6)
        else:
            ax.annotate(
                "",
                xy=(px + 0.40, py), xytext=(px, py),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, linestyle=style, mutation_scale=9),
                zorder=5,
            )
        txt(ax, px + 0.50, py, lab, fs=5.8, c=C_NAVY, ha="left", va="center")

    # =========================================== Cached-DFL vs Proposed
    cx2, cy2, cw2, ch2 = 6.00, 0.95, 4.55, 0.95
    draw_rounded_box(ax, cx2, cy2, cw2, ch2, facecolor="#FFFBEB", edgecolor=C_GOLD, linewidth=1.2, radius=0.10, zorder=4)
    txt(ax, cx2 + 0.12, cy2 + ch2 - 0.12, "CACHED-DFL vs PROPOSED", fs=7, c=C_GOLD, ha="left", va="top", weight="bold")
    txt(
        ax, cx2 + 0.12, cy2 + ch2 - 0.32,
        "Cached-DFL:\n• P2P opportunistic encounters\n• Relay previously seen models\n• Availability = mobility luck",
        fs=5.4, c=C_NAVY, ha="left", va="top",
    )
    txt(
        ax, cx2 + 2.30, cy2 + ch2 - 0.32,
        "Proposed:\n• Stable road aggregation hubs\n• θG + city adapters a_city\n• Prefetch by predicted route\n• Push before next-city entry",
        fs=5.4, c=C_NAVY, ha="left", va="top",
    )

    # ================================================ Novelty callout
    nx, ny, nw, nh = 10.75, 0.95, 4.95, 0.95
    draw_rounded_box(ax, nx, ny, nw, nh, facecolor=C_GOLD_LT, edgecolor=C_ORANGE, linewidth=1.6, radius=0.10, zorder=4)
    txt(ax, nx + 0.12, ny + nh - 0.12, "PROPOSED CONTRIBUTION", fs=7, c=C_ORANGE, ha="left", va="top", weight="bold")
    txt(
        ax, nx + 0.12, ny + nh - 0.32,
        "Not merely location-labelled caching.\n"
        "Geo-anchored city-model training +\n"
        "mobility-predicted destination-model handoff +\n"
        "global / regional model separation.\n"
        "Target benefit: higher accuracy after city\n"
        "transition and lower adaptation delay.",
        fs=5.4, c=C_NAVY, ha="left", va="top",
    )

    # ============================================ MNIST mapping footer
    draw_rounded_box(ax, 0.25, 0.08, 15.50, 0.72, facecolor="#EEF2FF", edgecolor=C_BLUE_MID, linewidth=1.0, radius=0.10, zorder=4)
    txt(ax, 0.40, 0.68, "MNIST SIMULATION MAPPING  (later experimental proxy)",
        fs=7, c=C_BLUE, ha="left", va="top", weight="bold")
    mapping = [
        ("Vehicle", "MNIST client"),
        ("City", "non-IID client group"),
        ("Road condition", "controlled MNIST corruption"),
        ("City adapter", "group-specific classifier adapter"),
        ("Toll / junction hub", "group edge aggregator"),
        ("Inter-city travel", "client changes group"),
        ("Model handoff", "destination-group model loaded before switch"),
    ]
    for i, (a, b) in enumerate(mapping):
        col = i % 4
        row = i // 4
        tx = 0.45 + col * 3.85
        ty = 0.48 - row * 0.22
        txt(ax, tx, ty, f"{a}  →  {b}", fs=5.6, c=C_NAVY, ha="left", va="center")

    # ------------------------------------------------------------------ Save
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(SVG_PATH, format="svg", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(PNG_PATH, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # Cleanup QA crops if present
    for p in OUT_DIR.glob("_crop_*.png"):
        p.unlink(missing_ok=True)

    print("Generated:")
    print("outputs/location_fl_training_flow.svg")
    print("outputs/location_fl_training_flow.png")


if __name__ == "__main__":
    build_diagram()

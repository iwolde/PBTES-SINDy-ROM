#!/usr/bin/env python3
"""Generate high-resolution (300 DPI) English publication figures for LaTeX manuscript.

Produces publication-grade figures matching the aesthetic quality, color palette,
and typography of the presentation slides, but fully labeled in English:
1. sensor_schema_publication.png (and sensor_schema_polished.png): 2D cross-section and axial layout (300 DPI)
2. roadmap_pipeline_publication.png: 4-path ROM discovery pipeline diagram (300 DPI)
3. cross_campaign_bar_chart.png: 9-campaign con-relleno generalization bar chart (300 DPI)
4. bootstrap_stability_bars_publication.png: 8-term bootstrap stability bars (300 DPI)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PROJECT_ROOT = Path(r"C:\Projects\SINDy")
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"
POLISHED_DIR = OUTPUT_DIR / "polished"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
POLISHED_DIR.mkdir(parents=True, exist_ok=True)

# Theme Palette (matching presentation deck)
DARK_BLUE = "#1B3A5C"
NAVY_HEADER = "#0F2537"
PATH_A_BLUE = "#2B6CB0"
PATH_B_TEAL = "#0E7490"
PATH_CD_PURPLE = "#7C3AED"
GREEN_ACCENT = "#16A34A"
RED_ACCENT = "#DC2626"
AMBER_ACCENT = "#D97706"
LIGHT_GRAY = "#F8FAFC"
CARD_BG = "#F1F5F9"
BORDER_GRAY = "#CBD5E1"


def _draw_axial_cross_section_en(ax: plt.Axes) -> None:
    """Draw vessel shell, annular zones, and thermocouples in R-Z space (English)."""
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-34, 34)
    ax.set_ylim(-8, 58)
    ax.set_aspect("equal")

    # Insulation & Vessel wall
    insul = patches.Rectangle(
        (-27, 0), 54, 50, linewidth=2.0,
        edgecolor=BORDER_GRAY, facecolor="#F8FAFC", zorder=1
    )
    vessel = patches.Rectangle(
        (-25, 0), 50, 50, linewidth=2.5,
        edgecolor=DARK_BLUE, facecolor="#FFFFFF", zorder=2
    )
    ax.add_patch(insul)
    ax.add_patch(vessel)

    # Annular zones with soft fills
    zones = [
        (0, 5, 0.22, "#38BDF8"),
        (5, 15, 0.16, "#4ADE80"),
        (15, 23, 0.16, "#FBBF24"),
        (23, 25, 0.22, "#F87171"),
    ]
    for _, r_out, alpha, col in zones:
        ax.add_patch(
            patches.Rectangle(
                (-r_out, 0), 2 * r_out, 50, facecolor=col,
                alpha=alpha, zorder=2
            )
        )

    # Grid levels A0 to A10
    for idx, z in enumerate(np.linspace(0, 50, 11)):
        ax.axhline(z, color="#CBD5E1", linestyle=":", linewidth=1.0, zorder=3)
        ax.text(
            -28.5, z, f"A{idx}", fontsize=12, va="center", ha="right",
            fontweight="bold", color=DARK_BLUE
        )
        for r in [0, 10, 19, 24]:
            if r == 0:
                ax.scatter(
                    [0], [z], color=DARK_BLUE, s=55, zorder=5,
                    edgecolors="white", linewidth=0.9
                )
            else:
                ax.scatter(
                    [-r, r], [z, z], color=DARK_BLUE, s=45, zorder=5,
                    edgecolors="white", linewidth=0.9
                )

    # Flow arrows
    ax.annotate(
        "Charging Flow (Top Inlet)", xy=(0, 47), xytext=(0, 55),
        arrowprops=dict(
            facecolor=GREEN_ACCENT, edgecolor=DARK_BLUE, width=3.2,
            headwidth=10.5, linewidth=0.9
        ),
        ha="center", fontsize=12.5, fontweight="bold", color=GREEN_ACCENT
    )
    ax.annotate(
        "Discharge Flow (Bottom Inlet)", xy=(0, 3), xytext=(0, -5.5),
        arrowprops=dict(
            facecolor=RED_ACCENT, edgecolor=DARK_BLUE, width=3.2,
            headwidth=10.5, linewidth=0.9
        ),
        ha="center", fontsize=12.5, fontweight="bold", color=RED_ACCENT
    )

    ax.set_xlabel("Radius $r$ [cm]", fontsize=13.5, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_ylabel("Axial Height $z$ [cm]", fontsize=13.5, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_title(
        "Axial Cross-Section ($R=25$ cm, $L=50$ cm)\n11 Levels (A0--A10) · 55 Interior Thermocouples",
        fontsize=14.0, fontweight="bold", color=DARK_BLUE, pad=12
    )
    ax.tick_params(labelsize=11.5)


def _draw_radial_annular_rings_en(ax: plt.Axes) -> None:
    """Draw top-down polar annular cross section (English)."""
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(-33, 33)
    ax.set_ylim(-33, 33)
    ax.set_aspect("equal")

    radii = [25, 23, 15, 5]
    colors = ["#F87171", "#FBBF24", "#4ADE80", "#38BDF8"]
    for r, col in zip(radii, colors):
        circle = patches.Circle(
            (0, 0), r, facecolor=col, alpha=0.32,
            edgecolor=DARK_BLUE, linewidth=1.6, zorder=2
        )
        ax.add_patch(circle)

    ax.scatter(
        [0], [0], color=DARK_BLUE, s=80, zorder=5,
        edgecolors="white", linewidth=1.1, label="Core Ring 0 ($r=0$ cm, 4.0%)"
    )
    ring_info = [
        (10, "#16A34A", "Mid-Inner Ring 1 ($r=10$ cm, 32.0%)"),
        (19, "#D97706", "Mid-Outer Ring 2 ($r=19$ cm, 48.6%)"),
        (24, "#DC2626", "Near-Wall Ring 3 ($r=24$ cm, 15.4%)"),
    ]
    for r, col, name in ring_info:
        angles = np.linspace(0, 2 * np.pi, 4, endpoint=False) + np.pi / 6
        ax.scatter(
            r * np.cos(angles), r * np.sin(angles), color=col, s=60, zorder=5,
            edgecolors="white", linewidth=0.9, label=name
        )

    ax.set_xlabel("Transverse Coordinate $x$ [cm]", fontsize=13.5, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_ylabel("Transverse Coordinate $y$ [cm]", fontsize=13.5, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_title(
        "Radial Annular Partition (Exact Areas)\n4 Concentric Shells · Area-Weighted Basis",
        fontsize=14.0, fontweight="bold", color=DARK_BLUE, pad=12
    )
    ax.tick_params(labelsize=11.5)
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95, edgecolor=BORDER_GRAY)


def generate_sensor_schema_publication() -> None:
    """Generate 300 DPI sensor schema in English."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.8), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")
    _draw_axial_cross_section_en(ax1)
    _draw_radial_annular_rings_en(ax2)
    fig.tight_layout()
    
    out1 = OUTPUT_DIR / "sensor_schema_publication.png"
    out2 = POLISHED_DIR / "sensor_schema_polished.png"
    fig.savefig(str(out1), dpi=300, bbox_inches="tight")
    fig.savefig(str(out2), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out1} & {out2}")


def generate_roadmap_pipeline_en() -> None:
    """Generate 4-path pipeline roadmap diagram in English."""
    fig, ax = plt.subplots(figsize=(16.5, 5.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    stages = [
        {
            "title": "Path A: Modal POD-SINDy",
            "sub": "ODEs on temporal modes $a_k(t)$\n$r=1$: $\\mathrm{RMSE}=47.1$ K\n$r\\geq 2$: Structural Collapse",
            "note": "Fails due to functional collinearity\nin modal cross-products ($P=0.00$)",
            "col": PATH_A_BLUE, "x": 0.40, "w": 3.60, "status": "r=1 VALID / r≥2 BLOCKED",
        },
        {
            "title": "Path B: 1D Area-Weighted PDE",
            "sub": "Weighted axial profile $\\langle T \\rangle(z,t)$\n$\\kappa \\approx 208.9$ (Well-conditioned)\nDiffusion excluded ($T_{zz}$ $P=0.00$)",
            "note": "Annular area weighting $\\Sigma w_i=1.0$\nFD noise on $\\Delta z = 5$ cm loses diffusion",
            "col": PATH_B_TEAL, "x": 4.40, "w": 3.60, "status": "PARTIAL (FD Noise)",
        },
        {
            "title": "Path C: 2D Strong-Form PDE",
            "sub": "Axisymmetric continuous $(r,z)$ PDE\nFD derivatives on noisy grid\n$\\kappa \\approx 2.3\\times 10^{15}$ (Ill-conditioned)",
            "note": "2nd-order derivatives on $(r,z)$\namplify experimental sensor noise",
            "col": PATH_CD_PURPLE, "x": 8.40, "w": 3.60, "status": "PARTIAL (Unstable Noise)",
        },
        {
            "title": "Path D: 2D Weak-Form WENDy",
            "sub": "Weak form (IBP) + Galerkin $r=3$\n$\\kappa = 623.1$, $\\alpha_r, \\alpha_z$ rescued\n$\\mathbf{RMSE = 44.24\\ \\mathrm{K}}$ (Stable)",
            "note": "0 FD noise on $T$ · Rescues $\\alpha_r, \\alpha_z$\nDissipative spectrum $\\lambda(A) < 0$",
            "col": DARK_BLUE, "x": 12.40, "w": 3.60, "status": "★ BEST ROM PARADIGM",
        },
    ]

    for s in stages:
        rect = patches.FancyBboxPatch(
            (s["x"], 0.45), s["w"], 4.9, boxstyle="round,pad=0.10",
            facecolor=s["col"], edgecolor=DARK_BLUE, linewidth=2.0
        )
        ax.add_patch(rect)
        # Title
        ax.text(
            s["x"] + s["w"] / 2, 4.85, s["title"], ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="#FFFFFF"
        )
        # Description
        ax.text(
            s["x"] + s["w"] / 2, 3.40, s["sub"], ha="center", va="center",
            fontsize=11.5, color="#FFFFFF", linespacing=1.35
        )
        # Technical Note / Motivation
        ax.text(
            s["x"] + s["w"] / 2, 2.00, s["note"], ha="center", va="center",
            fontsize=10.0, color="#E2E8F0", style="italic", linespacing=1.3
        )

        b_col = GREEN_ACCENT if "BEST" in s["status"] or "r=1 VALID" in s["status"] else AMBER_ACCENT
        if "BLOCKED" in s["status"]:
            b_col = RED_ACCENT
        badge = patches.FancyBboxPatch(
            (s["x"] + 0.20, 0.65), s["w"] - 0.40, 0.60,
            boxstyle="round,pad=0.08", facecolor=b_col, edgecolor="none"
        )
        ax.add_patch(badge)
        ax.text(
            s["x"] + s["w"] / 2, 0.95, s["status"], ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#FFFFFF"
        )

    # Connector arrows
    for x_arr in [4.05, 8.05, 12.05]:
        ax.annotate(
            "", xy=(x_arr + 0.30, 2.90), xytext=(x_arr - 0.05, 2.90),
            arrowprops=dict(arrowstyle="->", color=DARK_BLUE, lw=3.0)
        )

    fig.tight_layout()
    out = OUTPUT_DIR / "roadmap_pipeline_publication.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def generate_cross_campaign_bar_en() -> None:
    """Generate 300 DPI horizontal bar chart of 9 con-relleno campaigns in English."""
    campaigns = [
        "20260513 (23.0 h)", "20260514 [Benchmark] (94.9 h) ★", "20260518 (664.1 h)",
        "20260629 (167.7 h)", "20260708 (45.3 h)", "20260710 (71.4 h)",
        "20260713 (47.7 h)", "20260715 (46.7 h)", "20260717 (168.6 h)",
    ]
    campaigns = campaigns[::-1]
    rmses = [61.50, 31.47, 121.49, 66.00, 61.20, 29.15, 42.38, 41.67, 71.39]
    colors = [GREEN_ACCENT if r < 50 else (AMBER_ACCENT if r <= 80 else RED_ACCENT) for r in rmses]

    fig, ax = plt.subplots(figsize=(11.0, 6.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFA")

    y = np.arange(len(campaigns))
    bars = ax.barh(y, rmses, color=colors, edgecolor=DARK_BLUE, linewidth=1.0, height=0.65, zorder=3)
    bars[7].set_edgecolor("#DC2626")
    bars[7].set_linewidth(2.4)

    ax.axvline(
        44.24, color=GREEN_ACCENT, linestyle="--", linewidth=1.8,
        label="In-Sample Benchmark (44.24 K)", zorder=4
    )
    ax.axvline(
        58.47, color=RED_ACCENT, linestyle="--", linewidth=1.8,
        label="Campaign Mean (58.47 K)", zorder=4
    )

    for bar, r in zip(bars, rmses):
        ax.text(
            r + 2.5, bar.get_y() + bar.get_height() / 2, f"{r:.2f} K",
            va="center", ha="left", fontsize=11.5, fontweight="bold", color=DARK_BLUE
        )

    ax.set_yticks(y)
    ax.set_yticklabels(campaigns, fontsize=12, fontweight="bold", color=DARK_BLUE)
    ax.set_xlabel("Reconstruction $\\mathrm{RMSE}_T$ [K]", fontsize=13.5, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_title(
        "Multi-Campaign Generalization Fidelity (9 Packed-Bed Campaigns, $r=3$)",
        fontsize=14.5, fontweight="bold", color=DARK_BLUE, pad=12
    )
    ax.set_xlim(0, 150)
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=1)
    ax.legend(loc="upper right", fontsize=11.5, framealpha=0.95, edgecolor=BORDER_GRAY)
    ax.tick_params(labelsize=11.5)

    fig.tight_layout()
    out = OUTPUT_DIR / "cross_campaign_bar_chart.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def generate_bootstrap_stability_bars_en() -> None:
    """Generate 300 DPI bar chart of bootstrap stability probabilities (English)."""
    terms = [
        "$u\\,\\partial T/\\partial z$", "$u(T_{\\mathrm{in}}-T)$", "$u$",
        "$\\partial^2 T/\\partial z^2$", "$1$", "$\\nabla_r^2 T$",
        "$T\\,T_{\\mathrm{wall}}$", "$T$"
    ]
    p_boot = [1.00, 1.00, 1.00, 1.00, 1.00, 0.98, 0.66, 0.65]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAFA")

    y = np.arange(len(terms))
    colors = [GREEN_ACCENT if p >= 0.80 else AMBER_ACCENT for p in p_boot]

    bars = ax.barh(y, p_boot, color=colors, edgecolor=DARK_BLUE, linewidth=1.0, height=0.62, zorder=3)
    ax.axvline(
        0.80, color=RED_ACCENT, linestyle="--", linewidth=1.8,
        label="Acceptance Threshold $P_{\\mathrm{crit}} = 0.80$", zorder=4
    )

    for bar, p in zip(bars, p_boot):
        ax.text(
            p + 0.02, bar.get_y() + bar.get_height() / 2, f"$P={p:.2f}$",
            va="center", ha="left", fontsize=11.5, fontweight="bold", color=DARK_BLUE
        )

    ax.set_yticks(y)
    ax.set_yticklabels(terms, fontsize=12.5, fontweight="bold", color=DARK_BLUE)
    ax.set_xlabel("Bootstrap Inclusion Probability $P_{\\mathrm{boot}}$ ($B=100$ resamples)", fontsize=13.0, fontweight="bold", color=DARK_BLUE, labelpad=8)
    ax.set_title(
        "Per-Term Bootstrap Inclusion Probability for 2D WENDy (Packed Bed)",
        fontsize=14.0, fontweight="bold", color=DARK_BLUE, pad=12
    )
    ax.set_xlim(0, 1.18)
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=1)
    ax.legend(loc="lower left", fontsize=11.5, framealpha=0.95, edgecolor=BORDER_GRAY)
    ax.tick_params(labelsize=11.5)

    fig.tight_layout()
    out = OUTPUT_DIR / "bootstrap_stability_bars_publication.png"
    fig.savefig(str(out), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    generate_sensor_schema_publication()
    generate_roadmap_pipeline_en()
    generate_cross_campaign_bar_en()
    generate_bootstrap_stability_bars_en()
    print("All English publication figures generated successfully at 300 DPI.")

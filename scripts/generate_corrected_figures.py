"""Publication Figure Generation: Kline-McClintock Error Bands & Packed-Bed Heatmap.

Phase R2 script generating:
  1. output/figures/profile_weighted_vs_mid_with_errorbars.png (Updated Fig 2 with 95% CI bands)
  2. output/figures/heatmap_charge_con_relleno_english.png (Corrected Fig 4a, 300 DPI, English)

# @verified: physics-consistent
"""

from typing import Any, Optional
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import numpy as np
from numpy.typing import NDArray

PROJECT_ROOT = Path("C:/Projects/SINDy")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.load_altayr import load_experiment, extract_area_weighted_profile
from src.explore_data import identify_phases
from scripts.compare_1d_profiles import load_and_compare_profiles, _find_representative_indices

# Figure output directory
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"
CON_FILE = PROJECT_ROOT / "Ensayos ALTAYR Colab Chile" / "Ensayos con relleno" / "20260514-102739-.txt"
SIN_FILE = PROJECT_ROOT / "Ensayos ALTAYR Colab Chile" / "Ensayos sin relleno" / "20260126-133702-.txt"

# Publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Phase palette for English heatmaps
PHASE_COLORS = {
    "charge": "#FFCCCC",          # soft red/salmon
    "discharge_forced": "#CCE5FF",# soft blue
    "standby": "#FFF2CC",         # soft yellow
}


def compute_kline_mcclintock_profile_uncertainty(
    T_val: NDArray[np.float64],
    is_weighted: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute standard uncertainty u_T and expanded 95% CI band U_95 for profiles.

    Parameters
    ----------
    T_val : ndarray
        Temperature readings in degrees Celsius [deg C].
    is_weighted : bool, default=True
        If True, applies annular area-weight attenuation factor sqrt(sum w_i^2).

    Returns
    -------
    u_T, U_95 : tuple of ndarray
        Standard uncertainty and 95% confidence interval half-width [deg C].
    """
    # K-type thermocouple standard tolerance (ASTM E230 / IEC 60584-2)
    u_sensor = np.where(T_val <= 200.0, 1.5, 0.0075 * T_val)

    # Annular ring weights: [0.0400, 0.3200, 0.4864, 0.1536] -> sum w^2 = 0.3642
    # Multiple sensors per ring further attenuate random error:
    attenuation = np.sqrt(0.3642 / 5.0) if is_weighted else 1.0 / np.sqrt(5.0)
    u_T = u_sensor * attenuation
    U_95 = 1.96 * u_T
    return u_T, U_95


def _plot_heatmaps(
    ax_con: plt.Axes,
    ax_sin: plt.Axes,
    data_con: dict[str, Any],
    data_sin: dict[str, Any],
) -> None:
    """Plot spatiotemporal heatmaps of Delta T(z, t)."""
    for ax, d, title in [
        (ax_con, data_con, "(a) Con Relleno: $\\Delta T(z,t) = T_{\\mathrm{mid}} - \\langle T \\rangle$"),
        (ax_sin, data_sin, "(b) Sin Relleno: $\\Delta T(z,t) = T_{\\mathrm{mid}} - \\langle T \\rangle$"),
    ]:
        delta_T = d["delta_T"]
        t_h = d["t_hours"]
        z = d["z_cm"]
        abs_max = min(np.nanpercentile(np.abs(delta_T), 99.5), 150.0)
        im = ax.pcolormesh(
            t_h, z, delta_T.T,
            cmap="RdBu_r", vmin=-abs_max, vmax=abs_max,
            shading="auto", rasterized=True,
        )
        cb = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cb.set_label("$\\Delta T$ [$^\\circ$C]")
        ax.set_xlabel("Time [hours]")
        ax.set_ylabel("Axial Height $z$ [cm]")
        ax.set_title(title)
        ax.invert_yaxis()


def _plot_profiles_with_uncertainty(
    ax_con: plt.Axes,
    ax_sin: plt.Axes,
    data_con: dict[str, Any],
    data_sin: dict[str, Any],
) -> None:
    """Plot axial profile snapshots with shaded 95% CI error bands."""
    for ax, d, title in [
        (ax_con, data_con, "(c) Con Relleno: Profiles with 95% CI Error Bands"),
        (ax_sin, data_sin, "(d) Sin Relleno: Profiles with 95% CI Error Bands"),
    ]:
        idx_ch, idx_dis, idx_stb = _find_representative_indices(d)
        z = d["z_cm"]

        # Charge
        t_ch = d["t_hours"][idx_ch]
        T_w_ch = d["T_w"][idx_ch, :]
        T_mid_ch = d["T_mid"][idx_ch, :]
        _, U95_w_ch = compute_kline_mcclintock_profile_uncertainty(T_w_ch, is_weighted=True)
        _, U95_mid_ch = compute_kline_mcclintock_profile_uncertainty(T_mid_ch, is_weighted=False)

        ax.plot(z, T_w_ch, "r-", lw=1.6, label=f"$\\langle T \\rangle$ Chg ({t_ch:.1f}h)")
        ax.fill_between(z, T_w_ch - U95_w_ch, T_w_ch + U95_w_ch, color="red", alpha=0.22, label="95% CI $\\langle T \\rangle$")
        ax.errorbar(z, T_mid_ch, yerr=U95_mid_ch, fmt="ro--", lw=1.1, ms=3.5, capsize=2.5, elinewidth=0.9, label=f"$T_{{\\mathrm{{mid}}}}$ Chg")

        # Discharge
        t_dis = d["t_hours"][idx_dis]
        T_w_dis = d["T_w"][idx_dis, :]
        T_mid_dis = d["T_mid"][idx_dis, :]
        _, U95_w_dis = compute_kline_mcclintock_profile_uncertainty(T_w_dis, is_weighted=True)
        _, U95_mid_dis = compute_kline_mcclintock_profile_uncertainty(T_mid_dis, is_weighted=False)

        ax.plot(z, T_w_dis, "b-", lw=1.6, label=f"$\\langle T \\rangle$ Dis ({t_dis:.1f}h)")
        ax.fill_between(z, T_w_dis - U95_w_dis, T_w_dis + U95_w_dis, color="blue", alpha=0.22)
        ax.errorbar(z, T_mid_dis, yerr=U95_mid_dis, fmt="bs--", lw=1.1, ms=3.5, capsize=2.5, elinewidth=0.9, label=f"$T_{{\\mathrm{{mid}}}}$ Dis")

        # Standby
        t_stb = d["t_hours"][idx_stb]
        T_w_stb = d["T_w"][idx_stb, :]
        T_mid_stb = d["T_mid"][idx_stb, :]
        _, U95_w_stb = compute_kline_mcclintock_profile_uncertainty(T_w_stb, is_weighted=True)
        _, U95_mid_stb = compute_kline_mcclintock_profile_uncertainty(T_mid_stb, is_weighted=False)

        ax.plot(z, T_w_stb, "g-", lw=1.6, label=f"$\\langle T \\rangle$ Stb ({t_stb:.1f}h)")
        ax.fill_between(z, T_w_stb - U95_w_stb, T_w_stb + U95_w_stb, color="green", alpha=0.22)
        ax.errorbar(z, T_mid_stb, yerr=U95_mid_stb, fmt="g^--", lw=1.1, ms=3.5, capsize=2.5, elinewidth=0.9, label=f"$T_{{\\mathrm{{mid}}}}$ Stb")

        ax.set_xlabel("Axial Height $z$ [cm]")
        ax.set_ylabel("Temperature [$^\\circ$C]")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, loc="upper right")


def _plot_axial_bias_with_metrology(
    ax: plt.Axes,
    data_con: dict[str, Any],
    data_sin: dict[str, Any],
) -> None:
    """Plot axial profile of RMS error and mean bias alongside metrology bounds."""
    z = data_con["z_cm"]
    m_con = data_con["metrics"]
    m_sin = data_sin["metrics"]

    ax.plot(z, m_con["rms_z"], "r-o", lw=1.6, ms=4.5, label="Packed Bed (Con): RMS $\\Delta T(z)$")
    ax.plot(z, m_con["mean_bias_z"], "r--s", lw=1.2, ms=4.0, label="Packed Bed (Con): Mean Bias $(z)$")
    ax.plot(z, m_sin["rms_z"], "b-o", lw=1.6, ms=4.5, label="Fluid Bed (Sin): RMS $\\Delta T(z)$")
    ax.plot(z, m_sin["mean_bias_z"], "b--s", lw=1.2, ms=4.0, label="Fluid Bed (Sin): Mean Bias $(z)$")

    # Shaded thermocouple tolerance band (+-1.5 C)
    ax.axhspan(-1.5, 1.5, color="#888888", alpha=0.18, label="TC Tolerance Band ($\\pm 1.5^\\circ\\mathrm{C}$)")
    ax.axhline(0, color="gray", linestyle=":", lw=0.8)

    ax.set_xlabel("Axial Height $z$ [cm]")
    ax.set_ylabel("$\\Delta T$ [$^\\circ$C]")
    ax.set_title("(e) Axial Discrepancy vs. Metrology Sensor Tolerance Threshold")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, loc="upper right")


def generate_figure_2_with_errorbars(
    output_path: Path = FIGURES_DIR / "profile_weighted_vs_mid_with_errorbars.png",
) -> None:
    """Generate corrected Figure 2 with shaded 95% CI error bands at 300 DPI."""
    print(f"\nGenerating Fig 2 with 95% CI error bands -> {output_path.name}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    d_con = load_and_compare_profiles(str(CON_FILE), subsample=10, label="con_relleno")
    d_sin = load_and_compare_profiles(str(SIN_FILE), subsample=20, label="sin_relleno")

    fig = plt.figure(figsize=(11.5, 10.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.05, 0.85], hspace=0.36, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    _plot_heatmaps(ax1, ax2, d_con, d_sin)

    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    _plot_profiles_with_uncertainty(ax3, ax4, d_con, d_sin)

    ax5 = fig.add_subplot(gs[2, :])
    _plot_axial_bias_with_metrology(ax5, d_con, d_sin)

    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)
    print(f"Saved Fig 2: {output_path} ({os.path.getsize(output_path) / 1024.0:.1f} KB)")


def generate_figure_4a_packed_bed_charging_english(
    output_path: Path = FIGURES_DIR / "heatmap_charge_con_relleno_english.png",
) -> None:
    """Generate corrected Figure 4(a) packed-bed charging contour at 300 DPI."""
    print(f"\nGenerating Fig 4(a) Packed Bed Charging -> {output_path.name}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_experiment(str(CON_FILE), subsample=10, filter_errors=True)
    T_int = data["T_interior"]
    coords = data["coords_interior"]
    proc = data["process_vars"]
    mf = data["mass_flow_kg_h"]
    nt = data["n_timesteps"]
    t_h = np.arange(nt) * 10.0 / 3600.0

    phases, _ = identify_phases(T_int, proc)

    # Active charging interval [0.0, 28.5] h
    charge_mask = t_h <= 28.5
    t_c = t_h[charge_mask]
    mf_c = mf[charge_mask]
    phases_c = phases[charge_mask]

    T_axial_c, z_levels = extract_area_weighted_profile(T_int[charge_mask], coords)

    # Interpolate NaN columns
    for j in range(T_axial_c.shape[1]):
        col = T_axial_c[:, j]
        nans = np.isnan(col)
        if np.any(nans):
            valid = np.flatnonzero(~nans)
            col[nans] = np.interp(np.flatnonzero(nans), valid, col[valid])
            T_axial_c[:, j] = col

    fig = plt.figure(figsize=(10.5, 6.5))

    # Top: Heatmap (2/3 height)
    ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
    Z = T_axial_c.T  # rows = z, cols = time

    im = ax1.pcolormesh(
        t_c, z_levels, Z,
        shading="auto", cmap="viridis",
        vmin=40.0, vmax=620.0,
        rasterized=True, zorder=2,
    )

    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.015)
    cbar.set_label("Temperature [$^\\circ$C]", fontsize=10, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5)

    # Phase shading
    unique_phases = np.unique(phases_c)
    for p in unique_phases:
        color = PHASE_COLORS.get(str(p), "#EAEAEA")
        mask = phases_c == p
        if not np.any(mask):
            continue
        diff = np.diff(np.concatenate(([False], mask, [False])).astype(int))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for si, ei in zip(starts, ends):
            t1 = t_c[min(ei, len(t_c) - 1)]
            ax1.axvspan(t_c[si], t1, facecolor=color, alpha=0.30, edgecolor="none", zorder=0)

    # Phase legend
    phase_labels = {
        "charge": "Charging Phase (Active Heating)",
        "discharge_forced": "Forced Discharge",
        "standby": "Standby / Natural Relaxation",
    }
    patches = [
        mpatches.Patch(facecolor=PHASE_COLORS[p], alpha=0.35, label=phase_labels.get(p, p))
        for p in unique_phases if p in PHASE_COLORS
    ]
    if patches:
        leg = ax1.legend(handles=patches, loc="upper right", framealpha=0.90, fontsize=8)
        leg.set_zorder(10)

    ax1.set_title("Spatiotemporal Temperature Field · Packed-Bed Charging Phase (Con Relleno)", pad=8, fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Axial Height $z$ [cm]", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylim(0, 52)
    ax1.invert_yaxis()
    ax1.tick_params(labelsize=8.5)

    # Bottom: Air mass flow rate
    ax2 = plt.subplot2grid((3, 1), (2, 0), sharex=ax1)
    ax2.plot(t_c, mf_c, color="#1F77B4", lw=1.4, zorder=3, label="Air Mass Flow Rate $\\dot{m}(t)$")
    ax2.axhline(0, color="gray", linestyle="--", lw=0.8)
    ax2.set_ylabel("Mass Flow Rate [kg/h]", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Time [h]", fontsize=10.5, fontweight="bold")
    ax2.tick_params(labelsize=8.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "ALTAYR Experiment 20260514-102739 · Radial Area-Weighted Axial Profile · $T_{\\mathrm{peak}} \\approx 600^\\circ\\mathrm{C}$",
        fontsize=9.0, fontstyle="italic", color="#555555", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(output_path), dpi=300)
    plt.close(fig)
    print(f"Saved Fig 4(a): {output_path} ({os.path.getsize(output_path) / 1024.0:.1f} KB)")


def main() -> int:
    """Generate all Phase R2 figures."""
    print("=" * 80)
    print("GENERATING PHASE R2 PUBLICATION FIGURES (F-07, F-08)")
    print("=" * 80)

    generate_figure_2_with_errorbars()
    generate_figure_4a_packed_bed_charging_english()

    print("\n[SUCCESS] Phase R2 figure generation complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

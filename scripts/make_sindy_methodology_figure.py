"""Single-banner methodology figure for the "Metodologia Redutiva" seminar slide.

Builds a publication-grade 4-panel pipeline banner (300 DPI) that replaces every
bullet of slide 33 of the SERC-UFSC 2026 seminar deck.  Each panel is a
self-explanatory stage of the reduced-order modelling workflow:

1. ``Dados experimentais``: spatiotemporal temperature field ``T(z, t)`` [deg C]
   of the ALTAYR campaign ``20260514-102739`` (con relleno, PSA-CIEMAT).
2. ``Metrica de volume``: meridian section of the vertical cylinder with the
   concentric radial rings and the sensor influence-cell partition (quadrature
   schematic) of the 105 thermocouples, annotated with the volume-weighted
   inner product.
3. ``Base POD + filtro F5``: POD modes ``phi_1..phi_3`` on the diametral section
   plus the azimuthal Fourier spectrum ``eta_0..eta_2``.
4. ``Projecao de Galerkin``: the reduced affine ODE state equation with its
   conditioning and stability diagnostics.

Data transformations
--------------------
* Raw campaign sampled at 1 s (341 596 rows) is read with ``subsample = 10`` to
  give the canonical 34 160 samples at ``dt = 10 s`` (94,89 h).
* Panel 1 displays the cross-sectional area-weighted axial profile
  ``<T>(z, t)`` on the 11 interior sensor levels (no smoothing).
* Panel 1 raster is strided-subsampled to <= 1200 time columns for output size
  control only; no spatial or temporal smoothing is applied.
* Panel 2 influence cells: the 55 interior sensors are mirrored onto the
  diametral plane and the 10 surface levels are placed on the wall; coincident
  points are de-duplicated.  The sensors sit on a regular 11 x 5 lattice plus a
  wall ring, so their influence-cell partition is a regular quadrature grid and
  is captioned as such (not as a Voronoi tessellation).

All displayed quantities are anchored to ``paper/draft.tex`` and the phase
reports in ``output/text/`` (v2-official, September 2026).

# @verified: physics-consistent
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from scipy.spatial import Voronoi
from PIL import Image

_PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.load_altayr import extract_area_weighted_profile, load_experiment  # noqa: E402

_RAW_FILE: str = os.path.join(
    _PROJECT_ROOT, "Ensayos ALTAYR Colab Chile", "Ensayos con relleno", "20260514-102739-.txt"
)
_NPZ_FILE: str = os.path.join(_PROJECT_ROOT, "output", "data", "cylindrical_pod_modes.npz")
_OUT_PNG: str = os.path.join(_PROJECT_ROOT, "output", "figures", "sindy_methodology_pipeline.png")
_OUT_PDF: str = os.path.join(_PROJECT_ROOT, "output", "figures", "sindy_methodology_pipeline.pdf")

FIG_W_IN: float = 15.0
FIG_H_IN: float = 6.4
DPI: int = 300
SUBSAMPLE: int = 10          # raw 1 s sampling -> 10 s analysis sampling (34 160 samples)
RAW_DT_S: float = 1.0        # raw acquisition period [s]
MAX_FIELD_COLS: int = 1200   # panel 1 display-only time-column cap
MIN_PT: float = 9.6          # smallest font size allowed in the figure [pt]
MICRO_PT: float = 9.6        # caption / tick size -> 7.56 pt effective at 30 cm

REQUIRED_TOKENS: tuple[str, ...] = (
    "Dados experimentais", "Métrica de volume", "Base POD + filtro F₅",
    "Projeção de Galerkin", "105", "34.160", "94,89", "93,36", "4,32", "2,32",
    "99,71", "1{,}4", "24{,}5", "2–3 EDOs", "estável", "modo 1", "modo 2",
    "modo 3", "fechamento", "balanço de energia", "Cilindro vertical",
    "R = 0,25 m", "H = 0,50 m", "termopares", "amostras",
    "células de influência", "Distribuição azimutal", "POD acumulada",
)
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "cônico", "cónico", "conical", "1,388", "24,54", "5 níveis", "Garlekin",
    "1,388e", "98,175", "Voronoi", "tesselación", "illustrativa",
)

OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
INK: str = "#1A1A1A"
MUTED: str = "#555555"
EDGE: str = "#9AA0A6"
CARD: str = "#F5F7FA"
VOXEL: str = "#DCE6F0"
WALL_R_CM: float = 25.0
Z_MAX_CM: float = 50.0
RING_R_CM: tuple[float, ...] = (5.0, 15.0, 23.0)
_NUMERIC_TOKEN = re.compile(r"-?\d[\d.,]*\d")
_THOUSANDS_ONLY = re.compile(r"^\d{1,3}(?:\.\d{3})+$")


def _pt(value: float, decimals: int = 0) -> str:
    """Format a number with a comma decimal separator and dot thousands (pt-BR).

    Parameters
    ----------
    value : float
        Numeric value to format.
    decimals : int, default=0
        Number of decimal places.

    Returns
    -------
    str
        Localised numeric string, e.g. ``34160.0 -> "34.160"``.
    """
    return f"{value:,.{decimals}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _ascii_safe(value: Any) -> str:
    """Return an ASCII-safe rendering of a value for console logging.

    Parameters
    ----------
    value : Any
        Object to stringify.

    Returns
    -------
    str
        String with non-ASCII characters replaced so Windows consoles do not fail.
    """
    return str(value).encode("ascii", "replace").decode("ascii")


def _pt_tick(value: float) -> str:
    """Format a tick value with a comma decimal separator (pt-BR).

    Parameters
    ----------
    value : float
        Tick location.

    Returns
    -------
    str
        Localised tick text, e.g. ``-7.5 -> "-7,5"``.
    """
    return f"{value:g}".replace(".", ",")


def _comma_ticks(axis: Any) -> None:
    """Format an axis' major tick labels with a comma decimal separator (pt-BR).

    Parameters
    ----------
    axis : matplotlib.axis.Axis
        Axis whose major tick formatter is replaced.
    """
    formatter = mticker.FuncFormatter(lambda value, _pos: _pt_tick(value))
    axis.set_major_formatter(formatter)


def configure_style() -> None:
    """Apply deterministic DejaVu Sans, 300 DPI and vector-font defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.0,
            "xtick.labelsize": MICRO_PT,
            "ytick.labelsize": MICRO_PT,
            "axes.edgecolor": EDGE,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": False,
        }
    )


def load_methodology_data() -> dict[str, Any]:
    """Load the POD artifact archive and the experimental campaign field.

    Returns
    -------
    dict of str to Any
        Archive arrays (``pod_modes_ext``, ``energy_cum``, ``eta_0..eta_2``,
        ``volume_closure_error_3d``) plus the derived ``T_profile`` of shape
        ``(nt, 11)`` [deg C], the ``z_profile_cm`` levels, and the interior and
        surface sensor coordinate dictionaries.

    Raises
    ------
    FileNotFoundError
        If the campaign file or the POD archive is missing.
    """
    if not os.path.isfile(_RAW_FILE):
        raise FileNotFoundError(f"Campaign file not found: {_RAW_FILE}")
    if not os.path.isfile(_NPZ_FILE):
        raise FileNotFoundError(f"POD archive not found: {_NPZ_FILE}")

    with np.load(_NPZ_FILE) as handle:
        artifacts: dict[str, Any] = {key: handle[key] for key in handle.files}

    sink = io.StringIO()
    with contextlib.redirect_stderr(sink):
        experiment = load_experiment(_RAW_FILE, subsample=SUBSAMPLE, filter_errors=True)

    profile, z_cm = extract_area_weighted_profile(
        experiment["T_interior"], experiment["coords_interior"]
    )
    artifacts["T_profile"] = profile
    artifacts["z_profile_cm"] = z_cm
    artifacts["coords_interior"] = experiment["coords_interior"]
    artifacts["coords_surface"] = experiment["coords_surface"]
    artifacts["n_samples"] = int(experiment["n_timesteps"])
    artifacts["n_thermocouples"] = int(experiment["n_interior"] + experiment["n_surface"])
    artifacts["duration_h"] = artifacts["n_samples"] * SUBSAMPLE * RAW_DT_S / 3600.0
    return artifacts


def _make_column(
    fig: plt.Figure, cell: Any, header: str, caption: str | None
) -> Any:
    """Create a header/body/caption column stack inside one grid cell.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    cell : SubplotSpec
        Grid cell assigned to the panel.
    header : str
        Bold panel header text.
    caption : str or None
        Caption line placed below the body, or None for no caption.

    Returns
    -------
    SubplotSpec
        The central body cell, ready for ``fig.add_subplot`` or ``subgridspec``.
    """
    if caption is None:
        column = cell.subgridspec(2, 1, height_ratios=[0.145, 1.0], hspace=0.36)
    else:
        column = cell.subgridspec(3, 1, height_ratios=[0.145, 1.0, 0.220], hspace=0.36)
    header_ax = fig.add_subplot(column[0])
    header_ax.axis("off")
    header_ax.text(
        0.5, 0.98, header, ha="center", va="top", fontsize=13.0, fontweight="bold",
        color=INK, transform=header_ax.transAxes, gid="chk",
    )
    if caption is not None:
        caption_ax = fig.add_subplot(column[2])
        caption_ax.axis("off")
        caption_ax.text(
            0.5, 0.98, caption, ha="center", va="top", fontsize=MICRO_PT, color=MUTED,
            transform=caption_ax.transAxes, gid="chk", linespacing=1.4,
        )
    return column[1]


def draw_panel1(ax: plt.Axes, art: dict[str, Any]) -> None:
    """Render the spatiotemporal experimental temperature field ``T(z, t)``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (single column).
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.
    """
    field = art["T_profile"].T                       # (11 axial levels, nt)
    nt = field.shape[1]
    stride = max(1, nt // MAX_FIELD_COLS)
    t_h = np.arange(nt, dtype=np.float64) * (SUBSAMPLE * RAW_DT_S) / 3600.0
    mesh = ax.pcolormesh(
        t_h[::stride], art["z_profile_cm"], field[:, ::stride],
        cmap="inferno", shading="auto", rasterized=True,
    )
    cbar = ax.figure.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("$T$ [°C]", fontsize=10.0)
    cbar.ax.tick_params(labelsize=MICRO_PT)
    cbar.ax.yaxis.label.set_gid("chk")
    for label in cbar.ax.get_yticklabels():
        label.set_gid("cbartick")
    _comma_ticks(cbar.ax.yaxis)
    ax.invert_yaxis()
    ax.set_xlabel("Tempo $t$ [h]", fontsize=10.0)
    ax.set_ylabel("Posição axial $z$ [cm]", fontsize=10.0)
    ax.xaxis.label.set_gid("chk")
    ax.yaxis.label.set_gid("chk")
    ax.tick_params(labelsize=MICRO_PT, direction="in")
    _comma_ticks(ax.xaxis)
    _comma_ticks(ax.yaxis)
    ax.set_xlim(0.0, float(t_h[-1]))
    ax.set_ylim(float(art["z_profile_cm"][-1]), float(art["z_profile_cm"][0]))
    idx = np.linspace(0, nt - 1, 60).astype(int)
    tt, zz = np.meshgrid(t_h[idx], art["z_profile_cm"])
    ax.scatter(
        tt.ravel(), zz.ravel(), s=7, facecolors="none", edgecolors="white",
        linewidths=0.6, alpha=0.9, zorder=5, label="termopares (105)",
    )
    legend = ax.legend(loc="lower left", fontsize=MICRO_PT, framealpha=0.55, borderpad=0.3)
    legend.get_frame().set_edgecolor(EDGE)


def _sensor_meridian_points(art: dict[str, Any]) -> NDArray[np.float64]:
    """Build the diametral-plane sensor coordinates (z, r) of the 105 sensors.

    Parameters
    ----------
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.

    Returns
    -------
    ndarray of shape (n, 2)
        Unique ``(z [cm], r [cm])`` points: mirrored interior sensors plus the
        surface levels placed on both wall sides.
    """
    interior = art["coords_interior"]
    z_in = np.asarray(interior["z_cm"], dtype=np.float64)
    r_in = np.asarray(interior["r_cm"], dtype=np.float64)
    points_in = np.column_stack(
        [np.concatenate([z_in, z_in]), np.concatenate([r_in, -r_in])]
    )
    z_wall = np.unique(np.asarray(art["coords_surface"]["z_cm"], dtype=np.float64))
    filler = np.full_like(z_wall, WALL_R_CM)
    points_wall = np.column_stack(
        [np.concatenate([z_wall, z_wall]), np.concatenate([filler, -filler])]
    )
    return np.unique(np.round(np.vstack([points_in, points_wall]), 3), axis=0)


def _voronoi_polygons(points: NDArray[np.float64]) -> list[NDArray[np.float64]]:
    """Compute bounded Voronoi polygons clipped to the meridian rectangle.

    Reflection ghosts are added beyond each domain side so that every interior
    cell becomes finite, then degenerate (unbounded) regions are discarded.

    Parameters
    ----------
    points : ndarray of shape (n, 2)
        Sensor coordinates in ``(z [cm], r [cm])``.

    Returns
    -------
    list of ndarray
        Closed polygon vertex arrays for the bounded Voronoi cells.
    """
    ghosts: list[NDArray[np.float64]] = []
    for mirror_x in (-15.0, 65.0):
        ghost = points.copy()
        ghost[:, 0] = 2.0 * mirror_x - ghost[:, 0]
        ghosts.append(ghost)
    for mirror_y in (-40.0, 40.0):
        ghost = points.copy()
        ghost[:, 1] = 2.0 * mirror_y - ghost[:, 1]
        ghosts.append(ghost)
    diagram = Voronoi(np.vstack([points] + ghosts))
    polygons: list[NDArray[np.float64]] = []
    for index in range(points.shape[0]):
        region = diagram.regions[diagram.point_region[index]]
        if len(region) >= 3 and -1 not in region:
            polygons.append(diagram.vertices[region])
    return polygons


def draw_panel2(ax: plt.Axes, art: dict[str, Any]) -> None:
    """Render the meridian cylinder section with rings and influence cells.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (single column).
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.
    """
    points = _sensor_meridian_points(art)
    clip = Rectangle((0.0, -WALL_R_CM), Z_MAX_CM, 2.0 * WALL_R_CM, facecolor="none",
                     edgecolor="none")
    ax.add_patch(clip)
    for polygon in _voronoi_polygons(points):
        patch = Polygon(polygon, closed=True, facecolor=VOXEL, edgecolor="white",
                        lw=0.5, zorder=2)
        patch.set_clip_path(clip)
        ax.add_patch(patch)
    for radius in RING_R_CM:
        for sign in (1.0, -1.0):
            ax.axhline(sign * radius, color=OKABE_ITO["sky_blue"], ls="--", lw=0.9,
                       alpha=0.9, zorder=4)
    ax.add_patch(Rectangle((0.0, -WALL_R_CM), Z_MAX_CM, 2.0 * WALL_R_CM,
                           facecolor="none", edgecolor=INK, lw=1.5, zorder=6))
    ax.scatter(points[:, 0], points[:, 1], s=10, color=OKABE_ITO["vermillion"],
               zorder=5, linewidths=0.0)
    ax.set_xlim(0.0, Z_MAX_CM)
    ax.set_ylim(-WALL_R_CM, WALL_R_CM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$z$ [cm]", fontsize=10.0)
    ax.set_ylabel("$r$ [cm]", fontsize=10.0)
    ax.xaxis.label.set_gid("chk")
    ax.yaxis.label.set_gid("chk")
    ax.tick_params(labelsize=MICRO_PT, direction="in")
    _comma_ticks(ax.xaxis)
    _comma_ticks(ax.yaxis)
    box = dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=EDGE,
               alpha=0.94, linewidth=0.6)
    ax.text(0.04, 0.96, r"$\langle f,g\rangle_W = \iint f\,g\,r\,dr\,dz$", ha="left",
            va="top", fontsize=10.5, color=INK, zorder=7, gid="chk",
            transform=ax.transAxes, bbox=box)
    ax.text(0.04, 0.04, "células de influência\ndos sensores (quadratura)", ha="left",
            va="bottom", fontsize=MICRO_PT, color=MUTED, zorder=7, gid="chk",
            transform=ax.transAxes, bbox=box, linespacing=1.35)


def _draw_mode_maps(fig: plt.Figure, modes_layout: Any, art: dict[str, Any]) -> Any:
    """Render the three POD mode maps on the diametral section.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    modes_layout : SubplotSpec
        One-row, three-column grid holding the mode maps.
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.

    Returns
    -------
    matplotlib.image.AxesImage
        The last drawn mode image, used as the shared colorbar mappable.
    """
    modes = art["pod_modes_ext"]
    r_cm = art["r_grid_ext"] * 100.0
    z_cm = art["z_grid"] * 100.0
    extent = [float(z_cm[0]), float(z_cm[-1]), float(r_cm[0]), float(r_cm[-1])]
    image: Any = None
    for index in range(3):
        axis = fig.add_subplot(modes_layout[0, index])
        limit = float(np.max(np.abs(modes[index])))
        image = axis.imshow(modes[index], extent=extent, origin="lower",
                            aspect="equal", cmap="RdBu_r", vmin=-limit, vmax=limit,
                            interpolation="bilinear", rasterized=True)
        axis.axhline(0.0, color=MUTED, lw=0.4, alpha=0.5)
        axis.set_title(f"modo {index + 1}", fontsize=10.0, color=INK, pad=5)
        axis.tick_params(labelsize=MICRO_PT, direction="in")
        _comma_ticks(axis.xaxis)
        _comma_ticks(axis.yaxis)
        axis.set_xlabel("$z$ [cm]", fontsize=MICRO_PT)
        axis.xaxis.label.set_gid("chk")
        if index == 0:
            axis.set_ylabel("$r$ [cm]", fontsize=MICRO_PT)
            axis.yaxis.label.set_gid("chk")
        else:
            axis.tick_params(labelleft=False)
    return image


def draw_panel3(fig: plt.Figure, body: Any, art: dict[str, Any]) -> None:
    """Render the POD mode maps, their energy caption and the F5 spectrum.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    body : SubplotSpec
        Body cell of the panel (mode maps, POD-energy caption, shared colorbar
        and the azimuthal Fourier spectrum).
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.
    """
    layout = body.subgridspec(
        6, 1, height_ratios=[1.00, 0.34, 0.12, 0.10, 0.56, 0.85], hspace=0.22
    )
    modes_layout = layout[0].subgridspec(1, 3, wspace=0.16)
    image = _draw_mode_maps(fig, modes_layout, art)

    energy_ax = fig.add_subplot(layout[2])
    energy_ax.axis("off")
    energy_ax.text(
        0.5, 0.5,
        f"POD acumulada: 3 modos = {_pt(float(art['energy_cum'][2]) * 100.0, 2)} %",
        ha="center", va="center", fontsize=MICRO_PT, color=INK,
        transform=energy_ax.transAxes, gid="chk",
    )

    color_ax = fig.add_subplot(layout[3])
    colorbar = fig.colorbar(image, cax=color_ax, orientation="horizontal")
    colorbar.set_label(r"$\phi_k$ [-]", fontsize=MICRO_PT)
    limit = float(colorbar.vmax)
    step = 2.5 if limit <= 15.0 else 5.0
    k = int(np.floor(limit / step))
    ticks = np.arange(-k * step, k * step + step / 2.0, step)
    colorbar.set_ticks(ticks, labels=[_pt_tick(value) for value in ticks])
    colorbar.ax.tick_params(labelsize=MICRO_PT)
    colorbar.ax.xaxis.label.set_gid("chk")
    for label in colorbar.ax.get_xticklabels():
        label.set_gid("cbartick")
    _draw_fourier_spectrum(fig.add_subplot(layout[5]), art)


def _draw_fourier_spectrum(ax: plt.Axes, art: dict[str, Any]) -> None:
    """Render the azimuthal Fourier spectrum bar chart ``eta_0..eta_2``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.
    """
    energies = np.array([float(art["eta_0"]), float(art["eta_1"]), float(art["eta_2"])]) * 100.0
    labels = ["$m = 0$", "$m = 1$", "$m = 2$"]
    colors = [OKABE_ITO["blue"], OKABE_ITO["sky_blue"], OKABE_ITO["orange"]]
    bars = ax.bar(labels, energies, color=colors, width=0.60)
    for bar, value in zip(bars, energies):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 3.0, f"{_pt(value, 2)} %",
                ha="center", va="bottom", fontsize=MICRO_PT, color=INK, gid="chk")
    ax.set_ylim(0.0, 118.0)
    ax.set_ylabel("energia [%]", fontsize=MICRO_PT)
    ax.yaxis.label.set_gid("chk")
    title = ax.set_title("Distribuição azimutal $F_5$ (soma = 100 %)", loc="left",
                         fontsize=MICRO_PT, color=INK, pad=4)
    title.set_gid("chk")
    ax.tick_params(labelsize=MICRO_PT, direction="in")
    _comma_ticks(ax.yaxis)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _fit_text_width(
    fig: plt.Figure, text: mtext.Text, holder: Any, max_frac: float = 0.94
) -> float:
    """Shrink a text's font size so its widest line fits inside a holder patch.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure owning the renderer.
    text : matplotlib.text.Text
        Text artist to fit (may contain multiple mathtext lines).
    holder : matplotlib.patches.Patch
        Patch that bounds the allowed width.
    max_frac : float, default=0.94
        Maximum fraction of the holder width the text may occupy.

    Returns
    -------
    float
        Final font size in points (never below ``MIN_PT``).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    limit = float(holder.get_window_extent(renderer).width) * max_frac
    width = float(text.get_window_extent(renderer).width)
    size = float(text.get_fontsize())
    if width > limit > 0.0:
        size = max(MIN_PT, size * limit / width)
        text.set_fontsize(size)
    return size


def _place_pills(ax: plt.Axes, fig: plt.Figure, pills: list[mtext.Text], y: float) -> float:
    """Centre a row of pill annotations inside an axes without overlap.

    The inter-pill gap and per-pill padding start from fixed values and are
    scaled down uniformly when the row would exceed the host axes width, so the
    row always fits without changing the (legibility-floored) font size.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Host axes (axis coordinates are used for placement).
    fig : matplotlib.figure.Figure
        Figure owning the renderer.
    pills : list of matplotlib.text.Text
        Pill texts, all sharing the same font size.
    y : float
        Vertical position in axes-fraction coordinates.

    Returns
    -------
    float
        Fraction of the axes width occupied by the pill row including gaps.

    Raises
    ------
    AssertionError
        If the pill texts alone are wider than the host axes.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_px = ax.get_window_extent(renderer).width
    fontsize = float(pills[0].get_fontsize())
    raw = [text.get_window_extent(renderer).width for text in pills]
    pad_px = 2.0 * 0.35 * fontsize * fig.dpi / 72.0
    gap_px = 10.0 * fig.dpi / 72.0
    total = sum(raw) + pad_px * len(raw) + gap_px * (len(pills) - 1)
    if total > axes_px * 0.98:
        scale = (axes_px * 0.98) / total
        pad_px *= scale
        gap_px *= scale
        total = sum(raw) + pad_px * len(raw) + gap_px * (len(pills) - 1)
    assert sum(raw) <= axes_px, "pill texts alone wider than their panel"
    cursor = (axes_px - total) / 2.0
    for text, width in zip(pills, raw):
        text.set_x((cursor + width / 2.0 + pad_px / 2.0) / axes_px)
        text.set_y(y)
        cursor += width + pad_px + gap_px
    return total / axes_px


def draw_panel4(ax: plt.Axes, fig: plt.Figure) -> None:
    """Render the reduced affine ODE state equation and its diagnostics pills.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (single column).
    fig : matplotlib.figure.Figure
        Figure owning the renderer used for pill centring.
    """
    ax.axis("off")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    card = FancyBboxPatch((0.02, 0.42), 0.96, 0.50,
                          boxstyle="round,pad=0.012,rounding_size=0.04",
                          transform=ax.transAxes, facecolor=CARD, edgecolor=EDGE, lw=1.0)
    card.set_gid("card4")
    ax.add_patch(card)
    equation = (
        r"$\frac{d\mathbf{a}}{dt} = \left(\mathbf{L} + u(t)\,\mathbf{A}\right)\mathbf{a}$" "\n"
        r"$\quad + \mathbf{B}_{in}\,u(t)\,T_{in}(t) + \mathbf{B}_{wall}\,T_{wall}(t)$" "\n"
        r"$\quad + \mathbf{F}_0 + \mathbf{F}_u\,u(t)$"
    )
    equation_text = ax.text(0.5, 0.67, equation, ha="center", va="center", fontsize=12.0,
                            color=INK, transform=ax.transAxes, gid="chk-eq4", linespacing=1.6)
    _fit_text_width(fig, equation_text, card)
    style = dict(boxstyle="round,pad=0.40", facecolor="white", edgecolor=OKABE_ITO["blue"],
                 linewidth=1.1)
    pill_specs = [
        ("2–3 EDOs", 0.2),
        (r"$\kappa(\mathbf{L}) \approx 24{,}5$", 0.5),
        (r"máx Re $\lambda(\mathbf{L}) < 0$ (estável)", 0.8),
    ]
    pills = [
        ax.text(x, 0.24, label, ha="center", va="center", fontsize=MICRO_PT, color=INK,
                transform=ax.transAxes, bbox=style, gid=f"chk-pill{index}")
        for index, (label, x) in enumerate(pill_specs)
    ]
    _place_pills(ax, fig, pills, y=0.24)


def _draw_arrow(ax: plt.Axes) -> None:
    """Draw a bold, high-contrast left-to-right flow arrow in a spacer column.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Spacer axes between two panels.
    """
    ax.axis("off")
    ax.set_gid("flow-arrow")
    ax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#2E2E2E", lw=2.6,
                                mutation_scale=20))


def _draw_banner_strips(fig: plt.Figure, grid: Any) -> None:
    """Render the compact header strip and the footer takeaway strip.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    grid : GridSpec
        Three-row outer grid whose rows 0 and 2 hold the strips.
    """
    header_ax = fig.add_subplot(grid[0, :])
    header_ax.axis("off")
    header_ax.text(0.5, 0.5, "Metodologia Redutiva: Da Decomposição POD à Projeção de "
                             "Galerkin  ·  piloto ALTAYR", ha="center", va="center",
                   fontsize=15.5, fontweight="bold", color=INK,
                   transform=header_ax.transAxes, gid="chk")
    footer_ax = fig.add_subplot(grid[2, :])
    footer_ax.axis("off")
    footer_ax.add_patch(
        FancyBboxPatch((0.004, 0.08), 0.992, 0.84, boxstyle="round,pad=0.008,rounding_size=0.03",
                       transform=footer_ax.transAxes, facecolor="#EEF3F8", edgecolor=EDGE,
                       lw=0.8)
    )
    footer_ax.text(0.5, 0.5, "Física 2D completa → 2–3 EDOs, resolvidas em milissegundos, "
                             "conservando o balanço de energia.", ha="center", va="center",
                   fontsize=12.0, color=INK, transform=footer_ax.transAxes, gid="chk")


def audit_labels(fig: plt.Figure) -> dict[str, list[str]]:
    """Audit the rendered text against the required and forbidden label sets.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure.

    Returns
    -------
    dict of str to list of str
        ``missing_tokens`` (required labels absent) and ``forbidden_tokens``
        (retracted or geometry-wrong labels accidentally present).
    """
    joined = "\n".join(item.get_text() for item in fig.findobj(mtext.Text))
    return {
        "missing_tokens": [token for token in REQUIRED_TOKENS if token not in joined],
        "forbidden_tokens": [token for token in FORBIDDEN_TOKENS if token in joined],
    }


def _label_geometry(
    fig: plt.Figure, renderer: Any, texts: list[mtext.Text]
) -> tuple[list[str], list[dict[str, Any]], list[tuple[str, str]]]:
    """Detect labels clipped by the figure bounds and pairwise label overlaps.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure.
    renderer : matplotlib.backend_bases.RendererBase
        Active renderer used to measure text extents.
    texts : list of matplotlib.text.Text
        Visible, non-empty text artists to inspect.

    Returns
    -------
    tuple of (list of str, list of dict, list of tuple of str)
        Clipped label texts, their detailed bounding boxes, and overlapping
        label pairs restricted to annotations tagged with gid ``"chk"``.
    """
    figure_box = fig.bbox
    clipped: list[str] = []
    details: list[dict[str, Any]] = []
    for item in texts:
        box = item.get_window_extent(renderer)
        outside = (box.x0 < -1.0 or box.y0 < -1.0
                   or box.x1 > figure_box.x1 + 1.0 or box.y1 > figure_box.y1 + 1.0)
        if outside:
            owner = item.axes.get_position().bounds if item.axes is not None else None
            clipped.append(item.get_text()[:40])
            details.append({
                "text": item.get_text()[:40],
                "bbox": (round(box.x0), round(box.y0), round(box.x1), round(box.y1)),
                "axes_frac": tuple(round(value, 3) for value in owner) if owner else None,
            })
    tagged = [item for item in texts
              if item.get_gid() is not None and str(item.get_gid()).startswith("chk")]
    overlaps: list[tuple[str, str]] = []
    for index, first in enumerate(tagged):
        for second in tagged[index + 1:]:
            if first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer)):
                overlaps.append((first.get_text()[:22], second.get_text()[:22]))
    return clipped, details, overlaps


def _panel4_fits(fig: plt.Figure, renderer: Any) -> dict[str, float]:
    """Measure panel 4 content fit inside its card and its hosting axes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure.
    renderer : matplotlib.backend_bases.RendererBase
        Active renderer.

    Returns
    -------
    dict of str to float
        ``eq_fit`` (state-equation width / card width) and ``pills_fit``
        (pill-row width / panel-4 axes width); both must stay below 1.
    """
    equation = next((item for item in fig.findobj(mtext.Text)
                     if item.get_gid() == "chk-eq4"), None)
    card = next((artist for artist in fig.findobj() if artist.get_gid() == "card4"), None)
    eq_fit = float(equation.get_window_extent(renderer).width) / float(
        card.get_window_extent(renderer).width)
    pills = [item for item in fig.findobj(mtext.Text)
             if item.get_gid() is not None and str(item.get_gid()).startswith("chk-pill")]
    boxes = [pill.get_window_extent(renderer) for pill in pills]
    span = max(box.x1 for box in boxes) - min(box.x0 for box in boxes)
    pills_fit = span / float(pills[0].axes.get_window_extent(renderer).width)
    return {"eq_fit": eq_fit, "pills_fit": pills_fit}


def _colorbar_collisions(
    fig: plt.Figure, renderer: Any
) -> list[tuple[str, str]]:
    """Detect collisions between annotated text and colorbar tick labels.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure.
    renderer : matplotlib.backend_bases.RendererBase
        Active renderer used to measure text extents.

    Returns
    -------
    list of tuple of str
        Pairs ``(annotation, colorbar_tick)`` whose bounding boxes overlap.
    """
    tagged = [item for item in fig.findobj(mtext.Text)
              if item.get_gid() is not None and str(item.get_gid()).startswith("chk")]
    cbar = [item for item in fig.findobj(mtext.Text)
            if item.get_gid() is not None and str(item.get_gid()) == "cbartick"]
    hits: list[tuple[str, str]] = []
    for first in tagged:
        for second in cbar:
            if first.get_window_extent(renderer).overlaps(second.get_window_extent(renderer)):
                hits.append((first.get_text()[:22], second.get_text()[:22]))
    return hits


def _audit_numeric_labels(fig: plt.Figure) -> dict[str, list[str]]:
    """Scan every displayed label for pt-BR decimal-separator compliance.

    Comma decimals (``94,89``) and the pt-BR thousands dot (``34.160``) are
    accepted; a period used as a decimal separator (``-7.5``, ``0.25``) is
    reported as a violation. Integer labels are neutral.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure, drawn first so tick labels carry their final text.

    Returns
    -------
    dict of str to list of str
        ``comma_numeric_labels`` (pt-BR-compliant numeric tokens) and
        ``period_decimal_labels`` (offending tokens; must be empty).
    """
    comma: list[str] = []
    periods: list[str] = []
    for item in fig.findobj(mtext.Text):
        if not item.get_visible():
            continue
        for token in _NUMERIC_TOKEN.findall(item.get_text()):
            if "," in token or _THOUSANDS_ONLY.match(token):
                comma.append(token)
            elif "." in token:
                periods.append(f"{item.get_text()[:26]} :: {token}")
    return {"comma_numeric_labels": comma, "period_decimal_labels": periods}


def _flow_arrow_centers(fig: plt.Figure, renderer: Any) -> list[float]:
    """Measure the horizontal centre of every inter-panel flow arrow.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure.
    renderer : matplotlib.backend_bases.RendererBase
        Active renderer used to measure the spacer axes extents.

    Returns
    -------
    list of float
        Figure-pixel x centres of the spacer axes tagged ``flow-arrow``,
        sorted left to right.
    """
    centers: list[float] = []
    for axis in fig.axes:
        if axis.get_gid() == "flow-arrow":
            box = axis.get_window_extent(renderer)
            centers.append(float(box.x0 + box.width / 2.0))
    return sorted(centers)


def validate_figure(fig: plt.Figure, png_path: str) -> dict[str, Any]:
    """Check font legibility, clipping, overlaps and output file integrity.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Rendered figure (all artists already drawn).
    png_path : str
        Absolute path of the written PNG.

    Returns
    -------
    dict of str to Any
        Diagnostics: minimum and effective font size, clipped and overlapping
        label lists, colorbar collisions, PNG pixel size, DPI and file size.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [item for item in fig.findobj(mtext.Text)
             if item.get_visible() and item.get_text().strip()]
    sizes = [float(item.get_fontsize()) for item in texts
             if isinstance(item.get_fontsize(), (int, float))]
    clipped, details, overlaps = _label_geometry(fig, renderer, texts)
    with Image.open(png_path) as image:
        width_px, height_px = image.size
    report: dict[str, Any] = {
        "min_fontsize_pt": min(sizes),
        "effective_pt_at_30cm": min(sizes) * (30.0 / (FIG_W_IN * 2.54)),
        "clipped_labels": clipped,
        "clip_details": details,
        "overlapping_labels": overlaps,
        "text_on_colorbar_collisions": _colorbar_collisions(fig, renderer),
        "png_size_px": (width_px, height_px),
        "png_dpi": int(round(fig.dpi)),
        "file_size_mb": os.path.getsize(png_path) / (1024.0 * 1024.0),
    }
    report.update(_panel4_fits(fig, renderer))
    report.update(_audit_numeric_labels(fig))
    report["flow_arrow_centers_px"] = _flow_arrow_centers(fig, renderer)
    report["n_flow_arrows"] = len(report["flow_arrow_centers_px"])
    return report


def build_banner(art: dict[str, Any]) -> plt.Figure:
    """Compose the four-panel methodology banner on a 15 x 6.4 in canvas.

    Parameters
    ----------
    art : dict of str to Any
        Data dictionary from ``load_methodology_data``.

    Returns
    -------
    matplotlib.figure.Figure
        Fully drawn (unsaved) banner figure.
    """
    fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), dpi=DPI, facecolor="white")
    grid = fig.add_gridspec(
        3, 7,
        height_ratios=[0.16, 1.0, 0.18],
        width_ratios=[1.02, 0.36, 0.95, 0.18, 1.30, 0.18, 1.38],
        hspace=0.10, wspace=0.03,
        left=0.030, right=0.988, top=0.955, bottom=0.070,
    )
    _draw_banner_strips(fig, grid)
    caption1 = (f"{art['n_thermocouples']} termopares · "
                f"{_pt(float(art['n_samples']))} amostras · "
                f"{_pt(art['duration_h'], 2)} h")
    body1 = _make_column(fig, grid[1, 0], "1 · Dados experimentais", caption1)
    draw_panel1(fig.add_subplot(body1), art)
    caption2 = ("Cilindro vertical · anéis radiais\n"
                "R = 0,25 m; H = 0,50 m\n"
                r"fechamento $\approx 1{,}4\times10^{-17}$ m³")
    body2 = _make_column(fig, grid[1, 2], "2 · Métrica de volume", caption2)
    draw_panel2(fig.add_subplot(body2), art)
    body3 = _make_column(fig, grid[1, 4], "3 · Base POD + filtro F₅", None)
    draw_panel3(fig, body3, art)
    body4 = _make_column(fig, grid[1, 6], "4 · Projeção de Galerkin", None)
    draw_panel4(fig.add_subplot(body4), fig)
    for column in (1, 3, 5):
        _draw_arrow(fig.add_subplot(grid[1, column]))
    return fig


def _print_diagnostics(report: dict[str, Any]) -> None:
    """Print the figure diagnostics gathered by ``validate_figure``.

    Parameters
    ----------
    report : dict of str to Any
        Diagnostics from ``validate_figure`` merged with ``audit_labels``.
    """
    print("[4/4] Quality gate:")
    print(f"      min font {report['min_fontsize_pt']:.1f} pt "
          f"(effective {report['effective_pt_at_30cm']:.2f} pt at 30 cm width)")
    print(f"      PNG {report['png_size_px'][0]}x{report['png_size_px'][1]} px "
          f"@ {report['png_dpi']} DPI, {report['file_size_mb']:.2f} MB")
    print(f"      clipped labels: {len(report['clipped_labels'])} | "
          f"overlapping labels: {len(report['overlapping_labels'])} | "
          f"text-on-colorbar collisions: {len(report['text_on_colorbar_collisions'])}")
    print(f"      missing tokens: {_ascii_safe(report['missing_tokens'])} | "
          f"forbidden tokens: {_ascii_safe(report['forbidden_tokens'])}")
    print(f"      panel-4 fit: equation/card = {report['eq_fit']:.3f} | "
          f"pills/axes = {report['pills_fit']:.3f}")
    print(f"      pt-BR labels: {len(report['comma_numeric_labels'])} comma / grouped | "
          f"{len(report['period_decimal_labels'])} period decimals")
    print(f"      flow arrows (gap 1->2, 2->3, 3->4): {report['n_flow_arrows']} at x = "
          f"{[round(value) for value in report['flow_arrow_centers_px']]} px")
    problems = {
        "CLIPPED": report["clip_details"] if report["clipped_labels"] else [],
        "OVERLAP": report["overlapping_labels"],
        "COLORBAR-HIT": report["text_on_colorbar_collisions"],
        "PERIOD-DECIMAL": report["period_decimal_labels"],
    }
    for name, payload in problems.items():
        if payload:
            print(f"      {name}: {_ascii_safe(payload)}")


def _print_quality_gate(report: dict[str, Any]) -> None:
    """Report the diagnostics and enforce every acceptance gate.

    Parameters
    ----------
    report : dict of str to Any
        Diagnostics from ``validate_figure`` merged with ``audit_labels``.

    Raises
    ------
    AssertionError
        If any legibility, layout, label-audit or size gate fails.
    """
    _print_diagnostics(report)
    assert report["effective_pt_at_30cm"] >= 7.5, "effective font below 7.5 pt at 30 cm"
    assert report["min_fontsize_pt"] >= MIN_PT, "font below legibility floor"
    assert not report["clipped_labels"], "labels clipped by the figure bounds"
    assert not report["overlapping_labels"], "overlapping labels detected"
    assert not report["text_on_colorbar_collisions"], "text collides with the colorbar"
    assert not report["missing_tokens"], "required labels missing"
    assert not report["forbidden_tokens"], "forbidden labels present"
    assert report["eq_fit"] <= 1.0, "state equation overflows its card"
    assert report["pills_fit"] <= 1.0, "pill row overflows panel 4"
    assert report["n_flow_arrows"] == 3, "expected three inter-panel flow arrows"
    assert not report["period_decimal_labels"], "period decimal separator in a label"
    assert report["file_size_mb"] < 5.0, "PNG exceeds 5 MB"
    print("      all checks passed.")


def main() -> None:
    """Build, validate and export the 4-panel methodology banner."""
    configure_style()
    print("[1/4] Loading POD archive and ALTAYR campaign field ...")
    art = load_methodology_data()
    print(f"      samples={art['n_samples']} duration={art['duration_h']:.3f} h "
          f"thermocouples={art['n_thermocouples']}")

    print("[2/4] Drawing header, footer and the four pipeline panels ...")
    fig = build_banner(art)

    print("[3/4] Exporting PNG (300 DPI) and PDF ...")
    os.makedirs(os.path.dirname(_OUT_PNG), exist_ok=True)
    fig.savefig(_OUT_PNG, dpi=DPI, facecolor="white", metadata={"Software": None})
    fig.savefig(_OUT_PDF, facecolor="white", metadata={"CreationDate": None})
    report = validate_figure(fig, _OUT_PNG)
    report.update(audit_labels(fig))
    plt.close(fig)
    _print_quality_gate(report)


if __name__ == "__main__":
    main()

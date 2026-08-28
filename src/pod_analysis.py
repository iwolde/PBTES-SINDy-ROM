"""Proper Orthogonal Decomposition (POD) analysis for ALTAYR thermal data.

Performs SVD-based dimensionality reduction on temperature sensor matrices,
computing spatial modes, singular values, temporal coefficients, and providing
visualization utilities for modal analysis.

Convention
----------
   T_recon(t, i) = T_mean[i] + sum_j a_j(t) * phi_j[i]

where:
  - T_mean[i] is the temporal mean at sensor i
  - phi_j[i] is the j-th spatial mode (row j of Vt, unit norm from SVD)
  - a_j(t) = U[t, j] * S[j] is the j-th temporal coefficient

All functions handle NaN values in the input data using zero-mean imputation.
"""

__all__ = [
    "pod_decompose",
    "pod_energy",
    "pod_reconstruct",
    "pod_mode_heatmap",
    "plot_scree",
    "plot_coefficients",
]

import numpy as np


# =============================================================================
# Core POD functions
# =============================================================================

def pod_decompose(T_sensors: np.ndarray) -> tuple:
    """Perform SVD decomposition of a centered temperature matrix.

    Computes the Proper Orthogonal Decomposition using ``np.linalg.svd``
    with ``full_matrices=False``. NaN values are handled via column-wise
    mean computation with ``np.nanmean``, and remaining NaN entries in the
    centered matrix are imputed to 0.0 (zero-mean imputation).

    Parameters
    ----------
    T_sensors : np.ndarray, shape (nt, ns)
        Temperature matrix [deg C]. Rows are time steps, columns are
        sensors. May contain NaN values (sensor faults or missing data).

    Returns
    -------
    modes : np.ndarray, shape (r, ns)
        Spatial POD modes. Each row ``modes[j]`` is the j-th spatial mode
        phi_j with unit norm (from Vt in SVD).
    singular_values : np.ndarray, shape (r,)
        Singular values S[j] in descending order.
    coeffs : np.ndarray, shape (nt, r)
        Temporal coefficients a_j(t) = U[:, j] * S[j].
    T_mean : np.ndarray, shape (ns,)
        Temporal mean temperature at each sensor, computed with
        ``np.nanmean``. All-NaN columns have mean set to 0.0.

    Notes
    -----
    The reconstruction formula is::

        T_recon = T_mean + coeffs @ modes

    since ``coeffs @ modes = (U * S) @ Vt = T_centered``.
    """
    T_sensors = np.asarray(T_sensors, dtype=np.float64)
    nt, ns = T_sensors.shape

    # Column-wise temporal mean, ignoring NaN
    T_mean = np.nanmean(T_sensors, axis=0)
    # All-NaN columns → mean = 0.0
    T_mean = np.where(np.isnan(T_mean), 0.0, T_mean)

    # Center the data
    T_centered = T_sensors - T_mean[np.newaxis, :]
    # Zero-mean imputation: NaN entries → 0.0
    T_centered = np.where(np.isnan(T_centered), 0.0, T_centered)

    # SVD
    U, S, Vt = np.linalg.svd(T_centered, full_matrices=False)
    # U: (nt, r), S: (r,), Vt: (r, ns)

    modes = Vt                     # (r, ns) — each row is a spatial mode phi_j
    singular_values = S            # (r,)
    coeffs = U * S[np.newaxis, :]  # (nt, r) — temporal coefficients a_j(t)

    return modes, singular_values, coeffs, T_mean


def pod_energy(singular_values: np.ndarray) -> tuple:
    """Compute energy fractions and cumulative energy from singular values.

    Energy is defined as the squared singular values: E_j = S[j] ** 2.
    The total energy is the sum of all E_j. Energy fraction is the
    proportion of variance captured by each mode.

    Parameters
    ----------
    singular_values : np.ndarray, shape (r,)
        Singular values from SVD, in descending order.

    Returns
    -------
    energy_fraction : np.ndarray, shape (r,)
        Fraction of total energy for each mode: E_j / sum(E).
    cumulative_energy : np.ndarray, shape (r,)
        Cumulative energy fraction: sum(energy_fraction[:j+1]).
    """
    singular_values = np.asarray(singular_values, dtype=np.float64)
    total_energy = np.sum(singular_values ** 2)
    if total_energy == 0.0:
        r = singular_values.size
        return np.zeros(r, dtype=np.float64), np.zeros(r, dtype=np.float64)
    energy_fraction = singular_values ** 2 / total_energy
    cumulative_energy = np.cumsum(energy_fraction)
    return energy_fraction, cumulative_energy


def pod_reconstruct(
    modes: np.ndarray,
    coeffs: np.ndarray,
    T_mean: np.ndarray,
    n_modes: int,
) -> np.ndarray:
    """Reconstruct the temperature field using the first ``n_modes`` POD modes.

    Parameters
    ----------
    modes : np.ndarray, shape (r, ns)
        Spatial POD modes (rows are modes).
    coeffs : np.ndarray, shape (nt, r)
        Temporal coefficients a_j(t).
    T_mean : np.ndarray, shape (ns,)
        Temporal mean temperature at each sensor [deg C].
    n_modes : int
        Number of modes to retain for the reconstruction. Must be >= 1.

    Returns
    -------
    T_recon : np.ndarray, shape (nt, ns)
        Reconstructed temperature field [deg C].
    """
    if n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}")
    modes_r = modes[:n_modes, :]         # (n_modes, ns)
    coeffs_r = coeffs[:, :n_modes]        # (nt, n_modes)
    T_recon = T_mean[np.newaxis, :] + coeffs_r @ modes_r
    return T_recon


# =============================================================================
# Visualization functions
# =============================================================================

def pod_mode_heatmap(
    mode_vector: np.ndarray,
    coords: dict,
    title: str,
    ax=None,
):
    """Visualize a POD spatial mode on the (r, z) sensor geometry.

    Uses triangulated contour fill (``tricontourf``) for irregularly
    spaced sensors. Falls back to a scatter plot with diverging colormap
    if ``tricontourf`` fails (e.g., due to duplicate sensor coordinates).

    Parameters
    ----------
    mode_vector : np.ndarray, shape (ns,)
        Spatial mode amplitudes (one row of Vt from POD).
    coords : dict
        Dictionary with keys ``'r_cm'`` (radial position) and
        ``'z_cm'`` (axial position), each an array of shape (ns,).
    title : str
        Title string for the plot.
    ax : matplotlib.axes.Axes or None
        Optional axes to plot on. If None, a new figure is created.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the heatmap.
    """
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation, LinearTriInterpolator

    z_cm = np.asarray(coords["z_cm"], dtype=np.float64)
    r_cm = np.asarray(coords["r_cm"], dtype=np.float64)
    mode_vector = np.asarray(mode_vector, dtype=np.float64)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 8))

    vmax = np.nanmax(np.abs(mode_vector))
    # Guard against all-NaN or zero mode_vector
    if np.isnan(vmax) or vmax == 0.0:
        vmax = 1.0

    vmin = -vmax

    # Attempt tricontourf
    try:
        triang = Triangulation(z_cm, r_cm)
        # Verify triangulation is valid (not degenerate)
        if triang.triangles.shape[0] == 0:
            raise ValueError("Degenerate triangulation")

        cont = ax.tricontourf(
            triang, mode_vector, levels=20, cmap="RdBu_r",
            vmin=vmin, vmax=vmax,
        )
        cbar = plt.colorbar(cont, ax=ax)
        cbar.set_label("Mode amplitude")
    except (ValueError, RuntimeError):
        # Fallback: scatter plot with colored dots
        sc = ax.scatter(
            z_cm, r_cm, c=mode_vector, cmap="RdBu_r",
            vmin=vmin, vmax=vmax, s=80, edgecolors="k", linewidths=0.5,
        )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Mode amplitude")

    # Overlay sensor positions
    ax.scatter(z_cm, r_cm, c="k", s=10, zorder=5)

    ax.set_xlabel("z [cm]")
    ax.set_ylabel("r [cm]")
    ax.set_title(title)
    ax.set_ylim(0.0, 26.0)

    return ax


def plot_scree(
    singular_values: np.ndarray,
    cumulative: np.ndarray,
    ax=None,
):
    """Generate a scree plot showing individual and cumulative energy per mode.

    Displays a bar chart of energy fractions with a line overlay of
    cumulative energy, plus horizontal reference lines at 95 % and 99 %.

    Parameters
    ----------
    singular_values : np.ndarray, shape (r,)
        Singular values from SVD.
    cumulative : np.ndarray, shape (r,)
        Cumulative energy fraction from ``pod_energy``.
    ax : matplotlib.axes.Axes or None
        Optional axes. If None, a new figure is created.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the scree plot.
    """
    import matplotlib.pyplot as plt

    singular_values = np.asarray(singular_values, dtype=np.float64)
    cumulative = np.asarray(cumulative, dtype=np.float64)
    r_total = singular_values.size

    # Plot at most the first 20 modes
    n_plot = min(r_total, 20)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    # Individual energy fractions
    energy_frac, _ = pod_energy(singular_values)

    x = np.arange(1, n_plot + 1)
    ax.bar(
        x, energy_frac[:n_plot], color="steelblue", alpha=0.7,
        label="Individual energy",
    )

    # Cumulative line
    ax.plot(
        x, cumulative[:n_plot], "ro-", markersize=4, linewidth=2,
        label="Cumulative",
    )

    # Reference lines
    ax.axhline(0.95, color="gray", linestyle="--", alpha=0.7, label="95 %")
    ax.axhline(0.99, color="black", linestyle="--", alpha=0.7, label="99 %")

    ax.set_xlabel("Mode number")
    ax.set_ylabel("Energy fraction")
    ax.set_title("POD Scree Plot")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax


def plot_coefficients(
    t: np.ndarray,
    coeffs: np.ndarray,
    n_modes: int,
    phase_labels=None,
    ax=None,
):
    """Plot temporal POD coefficients a_j(t) with optional phase shading.

    Each modal coefficient time series is plotted as a separate line.
    Optional ``phase_labels`` can be used to shade background regions
    corresponding to different experimental phases (charge, discharge,
    standby).

    Parameters
    ----------
    t : np.ndarray, shape (nt,)
        Time axis values (can be indices or actual times).
    coeffs : np.ndarray, shape (nt, r_last)
        Temporal coefficients a_j(t) from ``pod_decompose``.
    n_modes : int
        Number of modes to plot (first ``n_modes`` columns of ``coeffs``).
    phase_labels : np.ndarray or None
        Optional array of phase label strings for time-resolved shading.
    ax : matplotlib.axes.Axes or None
        Optional axes. If None, a new figure is created.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the coefficient time series.
    """
    import matplotlib.pyplot as plt

    t = np.asarray(t, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    # Phase shading
    if phase_labels is not None:
        phase_labels = np.asarray(phase_labels)
        phase_colors = {
            "charge": "yellow",
            "discharge_forced": "lightblue",
            "standby": "lightgray",
        }
        unique_phases = np.unique(phase_labels)
        for phase in unique_phases:
            color = phase_colors.get(str(phase), "lightgray")
            mask = phase_labels == phase
            if not np.any(mask):
                continue
            # Find contiguous blocks
            diff = np.diff(np.concatenate(([False], mask, [False])).astype(int))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for si, ei in zip(starts, ends):
                ax.axvspan(t[si], t[min(ei, len(t) - 1)],
                           facecolor=color, alpha=0.3, edgecolor="none")

    # Coefficient lines
    for j in range(min(n_modes, coeffs.shape[1])):
        ax.plot(t, coeffs[:, j], linewidth=1, label=f"a{j + 1}(t)")

    ax.set_xlabel("Time index")
    ax.set_ylabel("Modal coefficient")
    ax.set_title("POD Temporal Coefficients")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return ax

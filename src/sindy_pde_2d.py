"""2D Axisymmetric Cylindrical PDE Discovery and Galerkin ROM for ALTAYR PBTES.

Implements the 2D (r, z) cylindrical PDE-SINDy pipeline:
  1. Sensor interpolation to axisymmetric (r, z) cylindrical grid
  2. Cylindrical inner product with volume weighting <f, g>_V
  3. Cylindrical spatial & temporal derivatives with r=0 regularization
  4. Candidate library construction for 2D axisymmetric PDEs
  5. Physics-constrained sparse identification (E-SINDy / lsq_linear)
  6. Cylindrical 2D weighted POD decomposition
  7. Galerkin projection to reduced-order ODEs (ROM r=2, 3, 5)
  8. Stiff forward ODE simulation and temperature field reconstruction

All quantities use explicit SI units: meters [m], seconds [s], Kelvin [K]
or degrees Celsius [deg C], mass flow rate [kg/s] or [kg/h].
"""

import sys
from typing import Any, Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import NearestNDInterpolator, griddata
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter


__all__ = [
    "interpolate_sensors_to_cylindrical_grid",
    "cylindrical_inner_product",
    "compute_cylindrical_derivatives",
    "build_pde_2d_library",
    "discover_pde_2d_sparse",
    "decompose_pod_cylindrical_2d",
    "project_pde_to_galerkin_ode",
    "simulate_galerkin_ode",
]


# =============================================================================
# 1. Grid & Sensor Interpolation
# =============================================================================

def _interpolate_single_snapshot(
    T_snap: NDArray[np.float64],
    r_coords_m: NDArray[np.float64],
    z_coords_m: NDArray[np.float64],
    R_mesh: NDArray[np.float64],
    Z_mesh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate a single time snapshot of 55 sensors onto (r, z) grid.

    Parameters
    ----------
    T_snap : ndarray, shape (ns,)
        Sensor temperatures at one time step.
    r_coords_m, z_coords_m : ndarray, shape (ns,)
        Sensor locations in meters.
    R_mesh, Z_mesh : ndarray, shape (nr, nz)
        2D coordinate meshgrids.

    Returns
    -------
    ndarray, shape (nr, nz)
        Interpolated 2D temperature field.
    """
    valid = ~np.isnan(T_snap)
    if not np.any(valid):
        return np.full_like(R_mesh, np.nan, dtype=np.float64)

    r_v = r_coords_m[valid]
    z_v = z_coords_m[valid]
    t_v = T_snap[valid]

    # Average duplicates at identical (r, z)
    pts_dict: dict[tuple[float, float], list[float]] = {}
    for r_i, z_i, t_i in zip(r_v, z_v, t_v):
        key = (round(float(r_i), 4), round(float(z_i), 4))
        pts_dict.setdefault(key, []).append(float(t_i))

    pts_uniq = np.array(list(pts_dict.keys()), dtype=np.float64)
    vals_uniq = np.array([np.mean(vals) for vals in pts_dict.values()], dtype=np.float64)

    if len(pts_uniq) < 3:
        # Fallback nearest
        nbr = NearestNDInterpolator(pts_uniq, vals_uniq)
        return nbr(R_mesh, Z_mesh)

    T_grid = griddata(pts_uniq, vals_uniq, (R_mesh, Z_mesh), method="linear")
    nan_mask = np.isnan(T_grid)
    if np.any(nan_mask):
        nbr = NearestNDInterpolator(pts_uniq, vals_uniq)
        T_grid[nan_mask] = nbr(R_mesh[nan_mask], Z_mesh[nan_mask])

    return T_grid


def _build_interpolation_basis(
    r_coords_m: NDArray[np.float64],
    z_coords_m: NDArray[np.float64],
    R_mesh: NDArray[np.float64],
    Z_mesh: NDArray[np.float64],
) -> tuple[dict[tuple[float, float], list[int]], list[tuple[float, float]], NDArray[np.float64]]:
    """Build basis mapping matrix for fast vectorized 2D interpolation."""
    pts_dict: dict[tuple[float, float], list[int]] = {}
    for idx, (r_i, z_i) in enumerate(zip(r_coords_m, z_coords_m)):
        key = (round(float(r_i), 4), round(float(z_i), 4))
        pts_dict.setdefault(key, []).append(idx)

    pts_uniq = np.array(list(pts_dict.keys()), dtype=np.float64)
    n_pts = len(pts_uniq)
    nr, nz = R_mesh.shape
    basis_weights = np.zeros((n_pts, nr, nz), dtype=np.float64)

    for j in range(n_pts):
        e_j = np.zeros(n_pts, dtype=np.float64)
        e_j[j] = 1.0
        w_grid = griddata(pts_uniq, e_j, (R_mesh, Z_mesh), method="linear")
        nan_m = np.isnan(w_grid)
        if np.any(nan_m):
            nbr = NearestNDInterpolator(pts_uniq, e_j)
            w_grid[nan_m] = nbr(R_mesh[nan_m], Z_mesh[nan_m])
        basis_weights[j] = w_grid

    return pts_dict, list(pts_dict.keys()), basis_weights


def interpolate_sensors_to_cylindrical_grid(
    T_sensors: NDArray[np.float64],
    coords_interior: dict[str, Any],
    nr: int = 26,
    nz: int = 51,
    r_max: float = 0.25,
    z_max: float = 0.50,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Map discrete interior sensors onto a regular axisymmetric grid (r, z).

    Parameters
    ----------
    T_sensors : ndarray, shape (nt, 55) or (55,)
        Interior thermocouple readings [deg C] or [K].
    coords_interior : dict
        Sensor coordinate dictionary containing 'r_cm' and 'z_cm'.
    nr : int, default=26
        Number of radial grid points.
    nz : int, default=51
        Number of axial grid points.
    r_max : float, default=0.25
        Maximum radius in meters [m].
    z_max : float, default=0.50
        Maximum axial height in meters [m].

    Returns
    -------
    T_2d : ndarray, shape (nt, nr, nz) or (nr, nz)
        Interpolated temperature field on cylindrical grid.
    r_grid : ndarray, shape (nr,)
        Radial coordinates [m], from 0 to r_max.
    z_grid : ndarray, shape (nz,)
        Axial coordinates [m], from 0 to z_max.
    """
    T_arr = np.asarray(T_sensors, dtype=np.float64)
    r_coords_m = np.asarray(coords_interior["r_cm"], dtype=np.float64) / 100.0
    z_coords_m = np.asarray(coords_interior["z_cm"], dtype=np.float64) / 100.0

    r_grid = np.linspace(0.0, r_max, nr, dtype=np.float64)
    z_grid = np.linspace(0.0, z_max, nz, dtype=np.float64)
    R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")

    is_1d = T_arr.ndim == 1
    if is_1d:
        T_arr = T_arr[np.newaxis, :]

    nt = T_arr.shape[0]

    # Precompute basis mapping
    pts_dict, _, basis_weights = _build_interpolation_basis(
        r_coords_m, z_coords_m, R_mesh, Z_mesh
    )
    n_pts = len(pts_dict)

    # Average sensor readings at duplicate locations
    T_uniq = np.zeros((nt, n_pts), dtype=np.float64)
    for j, col_indices in enumerate(pts_dict.values()):
        with np.errstate(all="ignore"):
            T_uniq[:, j] = np.nanmean(T_arr[:, col_indices], axis=1)

    # Fill any remaining NaNs across unique sensor locations per snapshot
    for i in range(nt):
        row = T_uniq[i]
        nan_m = np.isnan(row)
        if np.any(nan_m):
            valid_m = ~nan_m
            if np.any(valid_m):
                row[nan_m] = np.mean(row[valid_m])
            else:
                row.fill(300.0)

    # Fast vectorized tensor dot: (nt, n_pts) x (n_pts, nr, nz) -> (nt, nr, nz)
    T_2d = np.tensordot(T_uniq, basis_weights, axes=(1, 0))

    if is_1d:
        return T_2d[0], r_grid, z_grid
    return T_2d, r_grid, z_grid


# =============================================================================
# 2. Cylindrical Inner Product & Norms
# =============================================================================

def _compute_quadrature_weights_2d(
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute 2D trapezoidal volume quadrature weight matrix W(r, z).

    Parameters
    ----------
    r_grid : ndarray, shape (nr,)
        Radial coordinate vector [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinate vector [m].

    Returns
    -------
    W : ndarray, shape (nr, nz)
        Volume quadrature weights such that sum(W) = 1.0.
    """
    nr = len(r_grid)
    nz = len(z_grid)
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])
    R = float(r_grid[-1])
    L = float(z_grid[-1])

    w_r = np.full(nr, dr, dtype=np.float64)
    w_r[0] *= 0.5
    w_r[-1] *= 0.5

    w_z = np.full(nz, dz, dtype=np.float64)
    w_z[0] *= 0.5
    w_z[-1] *= 0.5

    norm_factor = 2.0 / (R ** 2 * L)
    W = norm_factor * (w_r * r_grid)[:, np.newaxis] * w_z[np.newaxis, :]
    return W


def cylindrical_inner_product(
    f_2d: NDArray[np.float64],
    g_2d: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
) -> float:
    """Evaluate cylindrical volume inner product <f, g>_V.

    <f, g>_V = (2 / (R^2 * L)) * \\int_0^L \\int_0^R f(r,z) g(r,z) r dr dz
    Normalized such that <1, 1>_V = 1.0.

    Parameters
    ----------
    f_2d, g_2d : ndarray, shape (nr, nz)
        2D spatial fields.
    r_grid : ndarray, shape (nr,)
        Radial coordinates [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinates [m].

    Returns
    -------
    float
        Inner product value.
    """
    f_arr = np.asarray(f_2d, dtype=np.float64)
    g_arr = np.asarray(g_2d, dtype=np.float64)
    W = _compute_quadrature_weights_2d(r_grid, z_grid)
    return float(np.sum(f_arr * g_arr * W))


# =============================================================================
# 3. Cylindrical Derivatives with r=0 Regularization
# =============================================================================

def _compute_radial_laplacian(
    T: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    dr: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute Tr, Trr, and regularized Lap_r for a 3D field (nt, nr, nz).

    Parameters
    ----------
    T : ndarray, shape (nt, nr, nz)
        Temperature array.
    r_grid : ndarray, shape (nr,)
        Radial coordinate vector.
    dr : float
        Radial grid spacing [m].

    Returns
    -------
    Tr, Trr, Lap_r : ndarray, shape (nt, nr, nz)
    """
    nt, nr, nz = T.shape
    Tr = np.zeros_like(T)
    Trr = np.zeros_like(T)
    Lap_r = np.zeros_like(T)

    # First radial derivative Tr (axisymmetry: Tr(r=0) = 0)
    Tr[:, 1:-1, :] = (T[:, 2:, :] - T[:, :-2, :]) / (2.0 * dr)
    Tr[:, 0, :] = 0.0
    Tr[:, -1, :] = (T[:, -1, :] - T[:, -2, :]) / dr

    # Second radial derivative Trr (axisymmetry: T(-dr)=T(dr))
    Trr[:, 1:-1, :] = (T[:, 2:, :] - 2.0 * T[:, 1:-1, :] + T[:, :-2, :]) / (dr ** 2)
    Trr[:, 0, :] = 2.0 * (T[:, 1, :] - T[:, 0, :]) / (dr ** 2)
    Trr[:, -1, :] = Trr[:, -2, :]

    # Radial Laplacian: Lap_r = Trr + (1/r)*Tr
    # Regularization at r=0: lim_{r->0} (1/r)*Tr = Trr => Lap_r|_{r=0} = 2*Trr
    Lap_r[:, 0, :] = 2.0 * Trr[:, 0, :]
    for i in range(1, nr):
        Lap_r[:, i, :] = Trr[:, i, :] + (1.0 / r_grid[i]) * Tr[:, i, :]

    return Tr, Trr, Lap_r


def compute_cylindrical_derivatives(
    T_2d: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
    smooth: bool = True,
    window_length: int = 5,
    polyorder: int = 2,
) -> dict[str, NDArray[np.float64]]:
    """Compute temporal and spatial derivatives for axisymmetric cylindrical PDE.

    Parameters
    ----------
    T_2d : ndarray, shape (nt, nr, nz)
        Temperature evolution on cylindrical grid.
    r_grid : ndarray, shape (nr,)
        Radial grid coordinates [m].
    z_grid : ndarray, shape (nz,)
        Axial grid coordinates [m].
    t_grid : ndarray, shape (nt,)
        Time coordinates [s].
    smooth : bool, default=True
        Whether to apply Savitzky-Golay smoothing along time.
    window_length : int, default=5
        SG filter window length.
    polyorder : int, default=2
        SG filter polynomial order.

    Returns
    -------
    dict
        Keys: 'Tt', 'Tr', 'Trr', 'Tz', 'Tzz', 'Lap_r', 'Lap_tot'.
    """
    T = np.asarray(T_2d, dtype=np.float64)
    nt, nr, nz = T.shape
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])

    # Temporal smoothing and gradient
    if smooth and nt >= window_length:
        w_len = window_length if window_length % 2 == 1 else window_length + 1
        T_smooth = savgol_filter(T, window_length=w_len, polyorder=polyorder, axis=0)
    else:
        T_smooth = T.copy()

    Tt = np.gradient(T_smooth, t_grid, axis=0) if nt > 1 else np.zeros_like(T)

    # Axial derivatives
    Tz = np.zeros_like(T)
    Tzz = np.zeros_like(T)
    Tz[:, :, 1:-1] = (T[:, :, 2:] - T[:, :, :-2]) / (2.0 * dz)
    Tz[:, :, 0] = (T[:, :, 1] - T[:, :, 0]) / dz
    Tz[:, :, -1] = (T[:, :, -1] - T[:, :, -2]) / dz

    Tzz[:, :, 1:-1] = (T[:, :, 2:] - 2.0 * T[:, :, 1:-1] + T[:, :, :-2]) / (dz ** 2)
    Tzz[:, :, 0] = Tzz[:, :, 1]
    Tzz[:, :, -1] = Tzz[:, :, -2]

    # Radial derivatives and Laplacian with r=0 regularization
    Tr, Trr, Lap_r = _compute_radial_laplacian(T, r_grid, dr)
    Lap_tot = Lap_r + Tzz

    return {
        "Tt": Tt,
        "Tr": Tr,
        "Trr": Trr,
        "Tz": Tz,
        "Tzz": Tzz,
        "Lap_r": Lap_r,
        "Lap_tot": Lap_tot,
    }


# =============================================================================
# 4. PDE-2D Candidate Library
# =============================================================================

def build_pde_2d_library(
    T_2d: NDArray[np.float64],
    derivs_2d: dict[str, NDArray[np.float64]],
    u: NDArray[np.float64],
    Tin: NDArray[np.float64],
    Twall: NDArray[np.float64],
    exclude_boundaries: bool = True,
) -> dict[str, Any]:
    """Construct 2D candidate library for axisymmetric PDE discovery.

    Parameters
    ----------
    T_2d : ndarray, shape (nt, nr, nz)
        Temperature field.
    derivs_2d : dict
        Output from compute_cylindrical_derivatives.
    u : ndarray, shape (nt,)
        Mass flow rate [kg/s] or [kg/h].
    Tin : ndarray, shape (nt,)
        Inlet fluid temperature [deg C] or [K].
    Twall : ndarray, shape (nt,)
        Containment wall temperature [deg C] or [K].
    exclude_boundaries : bool, default=True
        Exclude spatial boundary rows for regression fit matrix.

    Returns
    -------
    dict
        Keys: 'Theta_fit', 'Theta_full', 'feature_names', 'col_norms', 'kappa'.
    """
    T = np.asarray(T_2d, dtype=np.float64)
    nt, nr, nz = T.shape
    u_b = np.broadcast_to(u[:, np.newaxis, np.newaxis], (nt, nr, nz))
    Tin_b = np.broadcast_to(Tin[:, np.newaxis, np.newaxis], (nt, nr, nz))
    Tw_b = np.broadcast_to(Twall[:, np.newaxis, np.newaxis], (nt, nr, nz))

    # Subsample time steps if large to maintain fast, memory-efficient O(10^5) regression
    max_t_samples = 250
    t_step = max(1, nt // max_t_samples) if nt > max_t_samples else 1
    t_idx = np.arange(0, nt, t_step)

    r_sl = slice(1, -1) if (exclude_boundaries and nr > 2) else slice(None)
    z_sl = slice(1, -1) if (exclude_boundaries and nz > 2) else slice(None)

    T_sub = T[t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    u_sub = u_b[t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    Tin_sub = Tin_b[t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    Tw_sub = Tw_b[t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]

    Tz_sub = derivs_2d["Tz"][t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    Tzz_sub = derivs_2d["Tzz"][t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    Lapr_sub = derivs_2d["Lap_r"][t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]
    Laptot_sub = derivs_2d["Lap_tot"][t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl]

    terms_fit: list[tuple[str, NDArray[np.float64]]] = [
        ("1", np.ones_like(T_sub)),
        ("T", T_sub),
        ("T_z", Tz_sub),
        ("u*T_z", u_sub * Tz_sub),
        ("T_zz", Tzz_sub),
        ("Lap_r", Lapr_sub),
        ("Lap_tot", Laptot_sub),
        ("T*T_zz", T_sub * Tzz_sub),
        ("T*Lap_r", T_sub * Lapr_sub),
        ("T^2", T_sub ** 2),
        ("Tin", Tin_sub),
        ("Twall", Tw_sub),
        ("u*(Tin-T)", u_sub * (Tin_sub - T_sub)),
        ("Twall-T", Tw_sub - T_sub),
        ("T*Twall", T_sub * Tw_sub),
        ("u", u_sub),
    ]

    names = [name for name, _ in terms_fit]
    cols_fit = [arr.ravel() for _, arr in terms_fit]
    Theta_fit_raw = np.column_stack(cols_fit)

    col_norms = np.linalg.norm(Theta_fit_raw, axis=0)
    col_norms_safe = np.where(col_norms < 1e-12, 1.0, col_norms)
    Theta_fit = Theta_fit_raw / col_norms_safe[np.newaxis, :]
    kappa = float(np.linalg.cond(Theta_fit))

    # Construct target temporal derivative matching the subsample
    if "Tt" in derivs_2d:
        Tt_sub = derivs_2d["Tt"][t_idx[:, np.newaxis, np.newaxis], r_sl, z_sl].ravel()
    else:
        Tt_sub = np.zeros(Theta_fit_raw.shape[0], dtype=np.float64)

    return {
        "Theta_fit": Theta_fit,
        "Theta_fit_raw": Theta_fit_raw,
        "feature_names": names,
        "col_norms": col_norms_safe,
        "kappa": kappa,
        "Tt_fit": Tt_sub,
        "t_idx": t_idx,
    }


# =============================================================================
# 5. Sparse PDE-2D Identification
# =============================================================================

def _get_default_2d_bounds(
    feature_names: list[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return physical lower and upper sign bounds for 2D library features."""
    n_terms = len(feature_names)
    lb = np.full(n_terms, -np.inf, dtype=np.float64)
    ub = np.full(n_terms, np.inf, dtype=np.float64)

    for j, name in enumerate(feature_names):
        if name in ("u*T_z", "T_z", "T", "T^2", "T*Twall"):
            ub[j] = 0.0
        elif name in ("T_zz", "Lap_r", "Lap_tot", "T*T_zz", "T*Lap_r"):
            lb[j] = 0.0
        elif name in ("Tin", "Twall", "u*(Tin-T)", "Twall-T"):
            lb[j] = 0.0

    return lb, ub


def discover_pde_2d_sparse(
    Theta: NDArray[np.float64],
    Tt_flat: NDArray[np.float64],
    feature_names: list[str],
    alpha: float = 1e-4,
    threshold: float = 1e-3,
    physical_bounds: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None,
) -> dict[str, Any]:
    """Identify sparse 2D PDE governing equations with physical sign constraints.

    Parameters
    ----------
    Theta : ndarray, shape (M, n_terms)
        Normalized candidate feature matrix.
    Tt_flat : ndarray, shape (M,)
        Flattened temporal derivative.
    feature_names : list of str
        Names of library features.
    alpha : float, default=1e-4
        Regularization parameter.
    threshold : float, default=1e-3
        Hard threshold for sparsity pruning.
    physical_bounds : tuple of (lb, ub), optional
        Physical sign constraint bounds.

    Returns
    -------
    dict
        Keys: 'xi', 'equation', 'metadata', 'active_features'.
    """
    n_terms = Theta.shape[1]
    if physical_bounds is None:
        lb, ub = _get_default_2d_bounds(feature_names)
    else:
        lb, ub = physical_bounds

    try:
        res = lsq_linear(Theta, Tt_flat, bounds=(lb, ub), method="trf")
        xi = res.x.astype(np.float64)
    except Exception:
        xi = np.linalg.lstsq(Theta, Tt_flat, rcond=None)[0].astype(np.float64)

    # Thresholding & Refit
    active = np.abs(xi) >= threshold
    if np.any(active):
        active_idx = np.flatnonzero(active)
        try:
            res_refit = lsq_linear(
                Theta[:, active_idx], Tt_flat,
                bounds=(lb[active_idx], ub[active_idx]), method="trf"
            )
            xi_refit = np.zeros(n_terms, dtype=np.float64)
            xi_refit[active_idx] = res_refit.x
            xi = xi_refit
        except Exception:
            pass

    xi[np.abs(xi) < threshold] = 0.0
    active_mask = np.abs(xi) > 1e-15
    active_terms = [feature_names[j] for j in range(n_terms) if active_mask[j]]

    parts = [
        f"({coef:.6g})*{name}"
        for coef, name in zip(xi, feature_names)
        if abs(float(coef)) > 1e-15
    ]
    equation = "dT/dt = " + (" + ".join(parts) if parts else "0")

    metadata = {
        "n_active": int(np.sum(active_mask)),
        "active_terms": active_terms,
        "residual_rmse": float(np.sqrt(np.mean((Tt_flat - Theta @ xi) ** 2))),
        "kappa": float(np.linalg.cond(Theta)),
    }

    return {
        "xi": xi,
        "equation": equation,
        "metadata": metadata,
        "active_features": active_terms,
    }


# =============================================================================
# 6. Cylindrical 2D Weighted POD
# =============================================================================

def decompose_pod_cylindrical_2d(
    T_2d_series: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    n_modes: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Extract spatial modes orthonormal under cylindrical inner product.

    |<\phi_i, \phi_j>_V - \delta_ij| < 1e-6.
    Uses the Method of Snapshots (Sirovich 1987) with volume quadrature weights W(r, z)
    to guarantee numerical stability and exact regular behavior at r=0.

    Parameters
    ----------
    T_2d_series : ndarray, shape (nt, nr, nz)
        2D temperature evolution.
    r_grid : ndarray, shape (nr,)
        Radial coordinates [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinates [m].
    n_modes : int, default=5
        Number of POD modes to extract.

    Returns
    -------
    pod_modes : ndarray, shape (n_modes, nr, nz)
        Orthonormal cylindrical POD spatial modes.
    coeffs : ndarray, shape (nt, n_modes)
        Temporal modal coefficients a_k(t).
    singular_values : ndarray, shape (n_modes,)
        Singular values of weighted snapshot matrix.
    energy_cum : ndarray, shape (n_modes,)
        Cumulative modal energy fraction.
    T_mean_2d : ndarray, shape (nr, nz)
        Time-averaged 2D spatial mean temperature.
    """
    T = np.asarray(T_2d_series, dtype=np.float64)
    nt, nr, nz = T.shape
    T_mean_2d = np.nanmean(T, axis=0)
    T_mean_2d = np.where(np.isnan(T_mean_2d), 0.0, T_mean_2d)

    T_cent = T - T_mean_2d[np.newaxis, :, :]
    T_cent = np.where(np.isnan(T_cent), 0.0, T_cent)
    X_cent = T_cent.reshape((nt, nr * nz))

    W = _compute_quadrature_weights_2d(r_grid, z_grid)
    w_flat = W.ravel()
    M_dim = nr * nz
    n_keep = min(n_modes, nt, M_dim)

    pod_modes = np.zeros((n_keep, nr, nz), dtype=np.float64)

    if nt <= M_dim:
        # Snapshot correlation matrix C_ij = <T(ti) - T_mean, T(tj) - T_mean>_V
        C = (X_cent * w_flat[np.newaxis, :]) @ X_cent.T  # (nt, nt)
        eigvals, eigvecs = np.linalg.eigh(C)
        idx_sort = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx_sort], 0.0)
        eigvecs = eigvecs[:, idx_sort]
        S = np.sqrt(eigvals[:n_keep])
        total_energy = float(np.sum(eigvals))
        energy_cum = (np.cumsum(eigvals) / max(total_energy, 1e-12))[:n_keep]

        for k in range(n_keep):
            if S[k] > 1e-12:
                phi_flat = (eigvecs[:, k] @ X_cent) / S[k]
                pod_modes[k] = phi_flat.reshape((nr, nz))
    else:
        # Spatial weighted SVD on (nt, M) where M << nt
        sqrt_w = np.sqrt(w_flat)
        safe_sqrt_w = np.where(sqrt_w < 1e-12, 1.0, sqrt_w)
        X_w = X_cent * sqrt_w[np.newaxis, :]
        # Compute spatial covariance K = X_w^T X_w of size (M, M)
        K = X_w.T @ X_w  # (M, M)
        eigvals, eigvecs = np.linalg.eigh(K)
        idx_sort = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx_sort], 0.0)
        eigvecs = eigvecs[:, idx_sort]
        S = np.sqrt(eigvals[:n_keep])
        total_energy = float(np.sum(eigvals))
        energy_cum = (np.cumsum(eigvals) / max(total_energy, 1e-12))[:n_keep]

        for k in range(n_keep):
            v_k = eigvecs[:, k]
            phi_flat = v_k / safe_sqrt_w
            # Axisymmetric regularization at r=0
            phi_2d = phi_flat.reshape((nr, nz))
            phi_2d[0, :] = phi_2d[1, :]
            pod_modes[k] = phi_2d

    # Gram-Schmidt re-orthogonalization to guarantee exact orthonormality
    for i in range(n_keep):
        for j in range(i):
            ip_ji = cylindrical_inner_product(pod_modes[j], pod_modes[i], r_grid, z_grid)
            pod_modes[i] -= ip_ji * pod_modes[j]
        norm_i = np.sqrt(cylindrical_inner_product(pod_modes[i], pod_modes[i], r_grid, z_grid))
        if norm_i > 1e-12:
            pod_modes[i] /= norm_i
    # Vectorized cylindrical projection of centered snapshots onto spatial modes: (nt, M) @ (M, n_keep)
    pod_modes_flat = pod_modes.reshape((n_keep, nr * nz))
    coeffs = (X_cent * w_flat[np.newaxis, :]) @ pod_modes_flat.T

    return pod_modes, coeffs, S, energy_cum, T_mean_2d


# =============================================================================
# 7. Galerkin Projection to Reduced-Order ODEs
# =============================================================================

def _compute_mode_derivatives(
    phi: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Compute spatial derivatives for a 2D mode phi(r, z)."""
    nr = len(r_grid)
    nz = len(z_grid)
    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])

    phiz = np.zeros((nr, nz), dtype=np.float64)
    phizz = np.zeros((nr, nz), dtype=np.float64)
    phiz[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2.0 * dz)
    phiz[:, 0] = (phi[:, 1] - phi[:, 0]) / dz
    phiz[:, -1] = (phi[:, -1] - phi[:, -2]) / dz
    phizz[:, 1:-1] = (phi[:, 2:] - 2.0 * phi[:, 1:-1] + phi[:, :-2]) / (dz ** 2)
    phizz[:, 0] = phizz[:, 1]
    phizz[:, -1] = phizz[:, -2]

    _, _, Lap_r = _compute_radial_laplacian(phi[np.newaxis, :, :], r_grid, dr)
    Lap_r_2d = Lap_r[0]
    Lap_tot_2d = Lap_r_2d + phizz

    return {"z": phiz, "zz": phizz, "Lap_r": Lap_r_2d, "Lap_tot": Lap_tot_2d}


def project_pde_to_galerkin_ode(
    pde_model: dict[str, Any],
    pod_modes_2d: NDArray[np.float64],
    T_mean_2d: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
) -> dict[str, Any]:
    """Derive reduced-order ODE operators via Galerkin projection.

    \dot{a}_m = F_m(t) + \sum_k (L_mk + u(t)*A_mk) a_k + \sum_{j,k} Q_mjk a_j a_k
                + B_in,m * Tin(t) + B_wall,m * Twall(t).

    Parameters
    ----------
    pde_model : dict
        Discovered PDE dictionary with 'xi' (rescaled by col_norms) and 'feature_names'.
    pod_modes_2d : ndarray, shape (r_modes, nr, nz)
        Orthonormal spatial POD modes.
    T_mean_2d : ndarray, shape (nr, nz)
        Spatial mean temperature field.
    r_grid : ndarray, shape (nr,)
        Radial coordinates [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinates [m].

    Returns
    -------
    dict
        Galerkin ODE system operators: 'L', 'A', 'Q', 'F0', 'Fu', 'Bin', 'Bwall', 'B_u', 'W'.
    """
    r_modes = pod_modes_2d.shape[0]
    xi = np.asarray(pde_model["xi"], dtype=np.float64)
    feature_names = pde_model["feature_names"]
    coef_dict = {name: float(xi[i]) for i, name in enumerate(feature_names)}

    # Precompute mode derivatives
    d_mean = _compute_mode_derivatives(T_mean_2d, r_grid, z_grid)
    d_modes = [_compute_mode_derivatives(pod_modes_2d[k], r_grid, z_grid) for k in range(r_modes)]

    F0 = np.zeros(r_modes, dtype=np.float64)
    Fu = np.zeros(r_modes, dtype=np.float64)
    Bin = np.zeros(r_modes, dtype=np.float64)
    Bwall = np.zeros(r_modes, dtype=np.float64)
    B_u = np.zeros(r_modes, dtype=np.float64)
    Bu_in = np.zeros(r_modes, dtype=np.float64)
    L = np.zeros((r_modes, r_modes), dtype=np.float64)
    A = np.zeros((r_modes, r_modes), dtype=np.float64)
    W = np.zeros((r_modes, r_modes), dtype=np.float64)
    Q = np.zeros((r_modes, r_modes, r_modes), dtype=np.float64)

    e0 = np.array([cylindrical_inner_product(pod_modes_2d[m], np.ones_like(T_mean_2d), r_grid, z_grid) for m in range(r_modes)])
    m0 = np.array([cylindrical_inner_product(pod_modes_2d[m], T_mean_2d, r_grid, z_grid) for m in range(r_modes)])

    for name, c in coef_dict.items():
        if abs(c) < 1e-15:
            continue
        if name == "1":
            F0 += c * e0
        elif name == "u":
            B_u += c * e0
        elif name == "Tin":
            Bin += c * e0
        elif name == "Twall":
            Bwall += c * e0
        elif name == "T":
            F0 += c * m0
            L += c * np.eye(r_modes)
        elif name in ("T_z", "T_zz", "Lap_r", "Lap_tot"):
            op_key = {"T_z": "z", "T_zz": "zz", "Lap_r": "Lap_r", "Lap_tot": "Lap_tot"}[name]
            for m in range(r_modes):
                F0[m] += c * cylindrical_inner_product(pod_modes_2d[m], d_mean[op_key], r_grid, z_grid)
                for k in range(r_modes):
                    L[m, k] += c * cylindrical_inner_product(pod_modes_2d[m], d_modes[k][op_key], r_grid, z_grid)
        elif name == "u*T_z":
            for m in range(r_modes):
                Fu[m] += c * cylindrical_inner_product(pod_modes_2d[m], d_mean["z"], r_grid, z_grid)
                for k in range(r_modes):
                    A[m, k] += c * cylindrical_inner_product(pod_modes_2d[m], d_modes[k]["z"], r_grid, z_grid)
        elif name == "u*(Tin-T)":
            Bu_in += c * e0
            Fu -= c * m0
            A -= c * np.eye(r_modes)
        elif name == "Twall-T":
            Bwall += c * e0
            F0 -= c * m0
            L -= c * np.eye(r_modes)
        elif name == "T*Twall":
            Bwall += c * m0
            W += c * np.eye(r_modes)
        elif name == "T^2":
            for m in range(r_modes):
                F0[m] += c * cylindrical_inner_product(pod_modes_2d[m], T_mean_2d ** 2, r_grid, z_grid)
                for k in range(r_modes):
                    L[m, k] += 2.0 * c * cylindrical_inner_product(pod_modes_2d[m], T_mean_2d * pod_modes_2d[k], r_grid, z_grid)
                    for j in range(r_modes):
                        Q[m, j, k] += c * cylindrical_inner_product(pod_modes_2d[m], pod_modes_2d[j] * pod_modes_2d[k], r_grid, z_grid)
        elif name in ("T*T_zz", "T*Lap_r"):
            op_key = "zz" if name == "T*T_zz" else "Lap_r"
            for m in range(r_modes):
                F0[m] += c * cylindrical_inner_product(pod_modes_2d[m], T_mean_2d * d_mean[op_key], r_grid, z_grid)
                for k in range(r_modes):
                    L[m, k] += c * cylindrical_inner_product(pod_modes_2d[m], T_mean_2d * d_modes[k][op_key] + pod_modes_2d[k] * d_mean[op_key], r_grid, z_grid)
                    for j in range(r_modes):
                        Q[m, j, k] += c * cylindrical_inner_product(pod_modes_2d[m], pod_modes_2d[j] * d_modes[k][op_key], r_grid, z_grid)

    return {
        "F0": F0,
        "Fu": Fu,
        "Bin": Bin,
        "Bwall": Bwall,
        "B_u": B_u,
        "Bu_in": Bu_in,
        "L": L,
        "A": A,
        "W": W,
        "Q": Q,
        "pod_modes": pod_modes_2d,
        "T_mean": T_mean_2d,
    }


# =============================================================================
# 8. Stiff Forward ODE Simulation
# =============================================================================

def simulate_galerkin_ode(
    t_eval: NDArray[np.float64],
    a0: NDArray[np.float64],
    ode_system: dict[str, Any],
    u_func: Callable[[float], float],
    Tin_func: Callable[[float], float],
    Twall_func: Optional[Callable[[float], float]] = None,
    method: str = "Radau",
) -> dict[str, Any]:
    """Forward integrate the Galerkin reduced-order model.

    Parameters
    ----------
    t_eval : ndarray, shape (nt,)
        Time evaluation grid [s].
    a0 : ndarray, shape (r_modes,)
        Initial modal coefficients at t=0.
    ode_system : dict
        Operators from project_pde_to_galerkin_ode.
    u_func, Tin_func, Twall_func : callable
        Input functions of time t [s].
    method : str, default='Radau'
        Stiff ODE solver ('Radau' or 'BDF').

    Returns
    -------
    dict
        Keys: 't', 'a', 'T_rec', 'success', 'message'.
    """
    from scipy.integrate import solve_ivp

    t_arr = np.asarray(t_eval, dtype=np.float64)
    a_init = np.asarray(a0, dtype=np.float64)
    Tw_f = Twall_func if Twall_func is not None else (lambda t: 25.0)

    F0 = ode_system["F0"]
    Fu = ode_system["Fu"]
    Bin = ode_system["Bin"]
    Bwall = ode_system["Bwall"]
    B_u = ode_system["B_u"]
    Bu_in = ode_system.get("Bu_in", np.zeros_like(F0))
    L = ode_system["L"]
    A = ode_system["A"]
    W_mat = ode_system["W"]
    Q = ode_system["Q"]
    pod_modes = ode_system["pod_modes"]
    T_mean = ode_system["T_mean"]

    def _ode_rhs(t_val: float, a_vec: NDArray[np.float64]) -> NDArray[np.float64]:
        u_val = float(u_func(t_val))
        Tin_val = float(Tin_func(t_val))
        Tw_val = float(Tw_f(t_val))

        dadt = (
            F0
            + L @ a_vec
            + u_val * (Fu + A @ a_vec)
            + B_u * u_val
            + Bin * Tin_val
            + Bwall * Tw_val
            + Tw_val * (W_mat @ a_vec)
            + Bu_in * (u_val * Tin_val)
        )
        if np.any(np.abs(Q) > 1e-15):
            dadt += np.einsum("mjk,j,k->m", Q, a_vec, a_vec)
        return dadt

    sol = solve_ivp(
        fun=_ode_rhs,
        t_span=(float(t_arr[0]), float(t_arr[-1])),
        y0=a_init,
        t_eval=t_arr,
        method=method,
        rtol=1e-7,
        atol=1e-4,
    )

    if sol.success:
        a_sim = sol.y.T
        T_rec = T_mean[np.newaxis, :, :] + np.tensordot(a_sim, pod_modes, axes=(1, 0))
    else:
        a_sim = np.full((len(t_arr), len(a_init)), np.nan)
        T_rec = np.full((len(t_arr), T_mean.shape[0], T_mean.shape[1]), np.nan)

    return {
        "t": t_arr,
        "a": a_sim,
        "T_rec": T_rec,
        "success": sol.success,
        "message": sol.message,
    }

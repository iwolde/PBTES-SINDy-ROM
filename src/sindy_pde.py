"""PDE-SINDy on 1D axial temperature field for ALTAYR PBTES.

Identifies sparse PDEs of the form

    dT/dt = f(T, dT/dz, d^2T/dz^2, u(t), T_in(t), T_wall(t))

directly on the axial temperature profile T(z,t) extracted from the
INT-MID sensor ring at r = 10 cm, bypassing POD entirely.

Reference
---------
context/pde_sindy_implementation_plan.md (Path B plan)
context/supervisor_report_20260810_pde_sindy_methodology.md
"""

__all__ = [
    "extract_axial_profile",
    "compute_pde_derivatives",
    "build_pde_library",
    "discover_pde_sparse",
    "simulate_pde_ivp",
    "bootstrap_pde",
]

import sys
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter as _savgol_filter


# =============================================================================
# Function 1 — Axial profile extraction
# =============================================================================

_REPRESENTATIVE_COLS = [1, 6, 10, 16, 20, 26, 30, 36, 40, 46, 50]
_Z_CM_GRID = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)


def extract_axial_profile(
    T_interior: NDArray[np.float64],
    coords_interior: dict,
    r_target: float = 10.0,
    method: str = "single",
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
    """Extract 1D axial temperature profile T(z,t) from INT-MID sensors.

    Selects sensors at radial position ``r_target`` (default 10 cm) to
    form a uniform 11-point axial profile at z = [0, 5, ..., 50] cm
    with dz = 5 cm.

    At z = 0, column 0 (SP1001, r = 0 cm, INT-CENTER) is excluded
    because it may record a setpoint rather than a measurement.
    Column 1 (B2 at r = 10 cm, A0) is used instead.

    Parameters
    ----------
    T_interior : ndarray, shape (nt, 55)
        Interior temperature array from ``load_experiment``.
    coords_interior : dict of ndarray
        Coordinate dictionary from ``load_experiment``, with keys
        ``r_cm``, ``z_cm``, etc.
    r_target : float
        Radial position in cm to select. Default 10.0.
    method : str
        ``"single"``: use one representative column per axial level
        (recommended for Phase B1).
        ``"average"``: average all probes at ``r_target`` per level.

    Returns
    -------
    T_axial : ndarray, shape (nt, 11)
        Axial temperature profile T(z, t).
    z_cm : ndarray, shape (11,)
        Axial coordinates [0, 5, ..., 50] cm.
    col_indices : list of int
        Selected interior sensor data column indices (for ``"single"``)
        or per-level index groups (for ``"average"``).
    """
    T_interior = np.asarray(T_interior, dtype=np.float64)
    r_cm = np.asarray(coords_interior["r_cm"], dtype=np.float64)
    z_cm_full = np.asarray(coords_interior["z_cm"], dtype=np.float64)

    nt = T_interior.shape[0]
    z_unique = _Z_CM_GRID.copy()
    nz = len(z_unique)

    T_axial = np.zeros((nt, nz), dtype=np.float64)
    col_indices: list[int] = []

    if method == "single":
        cols = _REPRESENTATIVE_COLS
        if len(cols) != nz:
            raise ValueError(
                f"Representative columns list has {len(cols)} entries, "
                f"expected {nz}"
            )
        T_axial = T_interior[:, cols]
        col_indices = list(cols)

    elif method == "average":
        for k, z_val in enumerate(z_unique):
            mask = (np.abs(r_cm - r_target) < 0.5) & (
                np.abs(z_cm_full - z_val) < 0.5
            )
            cols_at_level = np.flatnonzero(mask)
            if cols_at_level.size == 0:
                raise ValueError(
                    f"No sensors at r={r_target} cm, z={z_val} cm"
                )
            T_axial[:, k] = np.nanmean(T_interior[:, cols_at_level], axis=1)
        col_indices = []  # no single-column mapping for "average"

    else:
        raise ValueError(
            f"Unknown method {method!r}. Use 'single' or 'average'."
        )

    return T_axial, z_unique, col_indices


# =============================================================================
# Function 2 — PDE derivative computation
# =============================================================================


def compute_pde_derivatives(
    T_axial: NDArray[np.float64],
    z_cm: NDArray[np.float64],
    t_sec: NDArray[np.float64],
    sg_window: int = 15,
    sg_poly: int = 3,
) -> dict[str, NDArray[np.float64]]:
    """Compute temporal and spatial derivatives for PDE-SINDy.

    Temporal derivatives are computed by applying a Savitzky-Golay
    filter independently to each axial level along the time axis,
    followed by central-difference differentiation on the smoothed
    data.

    Spatial derivatives use finite differences on the uniform
    dz = 5 cm grid.  Interior points (z = 5 to 45 cm) use central
    differences; boundaries use forward (z = 0) and backward
    (z = 50 cm) differences.  Tzz boundaries copy neighbour values
    (same pattern as Archive ``tools_V1_2.py``).

    Parameters
    ----------
    T_axial : ndarray, shape (nt, nz)
        Axial temperature field T(z, t).
    z_cm : ndarray, shape (nz,)
        Spatial grid in cm.
    t_sec : ndarray, shape (nt,)
        Time grid in seconds.
    sg_window : int
        Savitzky-Golay window length for temporal smoothing.  Must be
        odd and <= nt.
    sg_poly : int
        Savitzky-Golay polynomial order.

    Returns
    -------
    dict
        Keys ``"Tt"``, ``"Tz"``, ``"Tzz"`` — each an ndarray of shape
        ``(nt, nz)``.
    """
    T_axial = np.asarray(T_axial, dtype=np.float64)
    z_cm = np.asarray(z_cm, dtype=np.float64)
    t_sec = np.asarray(t_sec, dtype=np.float64)

    nt, nz = T_axial.shape
    dz = float(z_cm[1] - z_cm[0])

    if sg_window > nt:
        sg_window = nt if nt % 2 == 1 else nt - 1
    if sg_window % 2 == 0:
        sg_window -= 1
    if sg_window < 3:
        sg_window = 3

    # Temporal derivative via SG filter + gradient
    T_smooth = np.zeros_like(T_axial)
    for k in range(nz):
        T_smooth[:, k] = _savgol_filter(
            T_axial[:, k], window_length=sg_window, polyorder=sg_poly,
        )
    Tt = np.gradient(T_smooth, t_sec, axis=0)

    # Spatial derivatives
    Tz = np.zeros((nt, nz), dtype=np.float64)
    Tzz = np.zeros((nt, nz), dtype=np.float64)

    for n in range(nt):
        Tn = T_axial[n, :]

        # First derivative: central interior, forward at z=0, backward at z=L
        Tz[n, 1:-1] = (Tn[2:] - Tn[:-2]) / (2.0 * dz)
        Tz[n, 0] = (Tn[1] - Tn[0]) / dz
        Tz[n, -1] = (Tn[-1] - Tn[-2]) / dz

        # Second derivative: central interior, copy neighbour at boundaries
        Tzz[n, 1:-1] = (Tn[2:] - 2.0 * Tn[1:-1] + Tn[:-2]) / (dz * dz)
        Tzz[n, 0] = Tzz[n, 1]
        Tzz[n, -1] = Tzz[n, -2]

    return {"Tt": Tt, "Tz": Tz, "Tzz": Tzz}


# =============================================================================
# Function 3 — PDE candidate library
# =============================================================================


def build_pde_library(
    T_axial: NDArray[np.float64],
    derivs: dict[str, NDArray[np.float64]],
    u: NDArray[np.float64],
    T_in: NDArray[np.float64],
    T_wall: NDArray[np.float64],
    z_cm: Optional[NDArray[np.float64]] = None,
    include_nonlinear: bool = False,
    include_constant: bool = True,
) -> dict:
    """Build physics-constrained PDE candidate library.

    Flattens ``(nt, nz)`` fields to ``(nt * nz,)`` for global
    regression.  Constructs a 10-term minimal library (14-term
    extended with nonlinear corrections).  Rows at z = z_min and
    z = z_max (boundaries with lower-accuracy one-sided FD stencils)
    are excluded from the fit matrix but retained in the full matrix.

    Library columns are L2-normalized before regression.  Normalization
    factors are stored for later coefficient rescaling.

    Parameters
    ----------
    T_axial : ndarray, shape (nt, nz)
        Axial temperature field T(z, t).
    derivs : dict
        Output of ``compute_pde_derivatives`` with keys ``"Tz"``,
        ``"Tzz"``.
    u : ndarray, shape (nt,)
        Mass flow rate [kg/h] at each time step.
    T_in : ndarray, shape (nt,)
        Inlet temperature [deg C] at each time step.
    T_wall : ndarray, shape (nt,)
        Wall temperature [deg C] (scalar time series).
    z_cm : ndarray, shape (nz,) or None
        Spatial coordinates in cm.  If None, defaults to
        ``[0, 5, ..., 5*(nz-1)]`` cm.
    include_nonlinear : bool
        If True, add 4 nonlinear terms: T^2, T*Tz, T*Tzz, T*T_wall
        (14 total).
    include_constant : bool
        If True, include constant column ``1``.

    Returns
    -------
    dict
        Keys:
        - ``Theta_fit``: ndarray, shape ``(nt * (nz - 2), n_terms)``,
          boundary-excluded and L2-normalized feature matrix.
        - ``Theta_full``: ndarray, shape ``(nt * nz, n_terms)``,
          full un-normalized feature matrix.
        - ``Theta_fit_raw``: ndarray, shape ``(nt * (nz - 2), n_terms)``,
          un-normalized boundary-excluded matrix.
        - ``feature_names``: list of str.
        - ``col_norms``: ndarray, shape ``(n_terms,)``, L2 norms used
          for normalization.
        - ``kappa``: float, condition number of ``Theta_fit``.
    """
    T_axial = np.asarray(T_axial, dtype=np.float64)
    Tz = np.asarray(derivs["Tz"], dtype=np.float64)
    Tzz = np.asarray(derivs["Tzz"], dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    T_in = np.asarray(T_in, dtype=np.float64)
    T_wall = np.asarray(T_wall, dtype=np.float64)

    nt, nz = T_axial.shape

    if z_cm is None:
        z_cm = np.arange(nz, dtype=np.float64) * 5.0
    else:
        z_cm = np.asarray(z_cm, dtype=np.float64)
        if z_cm.shape != (nz,):
            raise ValueError(f"z_cm shape {z_cm.shape}, expected ({nz},)")

    if Tz.shape != (nt, nz):
        raise ValueError(f"Tz shape {Tz.shape}, expected ({nt}, {nz})")
    if Tzz.shape != (nt, nz):
        raise ValueError(f"Tzz shape {Tzz.shape}, expected ({nt}, {nz})")
    if u.shape != (nt,):
        raise ValueError(f"u shape {u.shape}, expected ({nt},)")
    if T_in.shape != (nt,):
        raise ValueError(f"T_in shape {T_in.shape}, expected ({nt},)")
    if T_wall.shape != (nt,):
        raise ValueError(f"T_wall shape {T_wall.shape}, expected ({nt},)")

    N_full = nt * nz

    # Flatten
    T_flat = T_axial.ravel()
    Tz_flat = Tz.ravel()
    Tzz_flat = Tzz.ravel()
    u_flat = np.repeat(u, nz)
    T_in_flat = np.repeat(T_in, nz)
    T_wall_flat = np.repeat(T_wall, nz)

    columns: list[NDArray[np.float64]] = []
    names: list[str] = []

    # 1 — T_z
    columns.append(Tz_flat)
    names.append("T_z")
    # 2 — T_zz
    columns.append(Tzz_flat)
    names.append("T_zz")
    # 3 — u * T_z
    columns.append(u_flat * Tz_flat)
    names.append("u*T_z")
    # 4 — u * T_zz
    columns.append(u_flat * Tzz_flat)
    names.append("u*T_zz")
    # 5 — T
    columns.append(T_flat)
    names.append("T")
    # 6 — u * T
    columns.append(u_flat * T_flat)
    names.append("u*T")
    # 7 — T_wall
    columns.append(T_wall_flat)
    names.append("T_wall")
    # 8 — T_in
    columns.append(T_in_flat)
    names.append("T_in")
    # 9 — 1
    if include_constant:
        columns.append(np.ones(N_full, dtype=np.float64))
        names.append("1")
    # 10 — u
    columns.append(u_flat)
    names.append("u")

    # Extended nonlinear terms
    if include_nonlinear:
        columns.append(T_flat ** 2)
        names.append("T^2")
        columns.append(T_flat * Tz_flat)
        names.append("T*T_z")
        columns.append(T_flat * Tzz_flat)
        names.append("T*T_zz")
        columns.append(T_flat * T_wall_flat)
        names.append("T*T_wall")

    Theta_full = np.column_stack(columns)

    # Boundary row exclusion: rows at z_min and z_max
    z_min = float(z_cm[0])
    z_max = float(z_cm[-1])
    z_flat = np.tile(z_cm, nt)
    interior_mask = (z_flat != z_min) & (z_flat != z_max)
    fit_idx = np.flatnonzero(interior_mask)

    Theta_fit_raw = Theta_full[fit_idx, :]

    # Column normalization
    col_norms = np.linalg.norm(Theta_fit_raw, axis=0)
    col_norms_safe = np.where(col_norms < 1e-12, 1.0, col_norms)
    Theta_fit = Theta_fit_raw / col_norms_safe[np.newaxis, :]

    kappa = float(np.linalg.cond(Theta_fit))

    return {
        "Theta_fit": Theta_fit,
        "Theta_full": Theta_full,
        "Theta_fit_raw": Theta_fit_raw,
        "feature_names": names,
        "col_norms": col_norms_safe,
        "kappa": kappa,
    }


def _incremental_constrained_selection(
    Theta: NDArray[np.float64],
    Tt_flat: NDArray[np.float64],
    feature_names: list[str],
    max_terms: int = 6,
) -> dict:
    """Incremental constrained forward selection with physics-guided priority.

    Adds terms one at a time in priority order. Each candidate is tested
    with scipy.optimize.lsq_linear with sign bounds. Terms that fail to
    reduce residual by > 1% are rejected.

    Parameters
    ----------
    Theta : ndarray, shape (M, n_terms)
        Normalized candidate library.
    Tt_flat : ndarray, shape (M,)
        Temporal derivative.
    feature_names : list of str
        Feature names matching column order.
    max_terms : int
        Maximum number of active terms to select.

    Returns
    -------
    dict
        Keys: xi, equation, metadata.
    """
    from scipy.optimize import lsq_linear

    _, n_terms = Theta.shape
    kappa_theta = float(np.linalg.cond(Theta))

    lb = np.full(n_terms, -np.inf, dtype=np.float64)
    ub = np.full(n_terms, np.inf, dtype=np.float64)
    for j, name in enumerate(feature_names):
        if name in ("u*T_z", "T*T_z"):
            ub[j] = 0.0
        elif name in ("T_zz", "u*T_zz", "T*T_zz"):
            lb[j] = 0.0
        elif name in ("T", "u*T"):
            ub[j] = 0.0
        elif name in ("T_wall", "T_in"):
            lb[j] = 0.0
        elif name == "T_z":
            ub[j] = 0.0

    print(f"  Constrained bounds ({n_terms} terms):")
    for idx, name in enumerate(feature_names):
        lb_str = f"{lb[idx]:.0e}" if np.isfinite(lb[idx]) else "-inf"
        ub_str = f"{ub[idx]:.0e}" if np.isfinite(ub[idx]) else "+inf"
        print(f"    {name}: [{lb_str}, {ub_str}]")

    priority = ["T_zz", "T_z", "T_wall", "1", "T", "u*T_z", "u*T_zz",
                "u*T", "u", "T_in", "T^2", "T*T_z", "T*T_zz", "T*T_wall"]

    priority_idx = []
    for term_name in priority:
        if term_name in feature_names:
            priority_idx.append(feature_names.index(term_name))

    active_set = []
    residual_current = float(np.sum(Tt_flat ** 2))
    xi = np.zeros(n_terms, dtype=np.float64)
    n_boundary_active = 0

    for candidate_j in priority_idx:
        if len(active_set) >= max_terms:
            break
        if candidate_j in active_set:
            continue

        test_set = active_set + [candidate_j]
        test_idx = np.array(test_set, dtype=np.int64)
        Theta_test = Theta[:, test_idx]
        lb_test = lb[test_idx]
        ub_test = ub[test_idx]

        try:
            result = lsq_linear(
                Theta_test, Tt_flat,
                bounds=(lb_test, ub_test), method='trf',
            )
            xi_test = result.x.astype(np.float64)
        except Exception:
            continue

        residual_new = float(np.sum((Tt_flat - Theta_test @ xi_test) ** 2))
        rel_improvement = (
            (residual_current - residual_new) / residual_current
            if residual_current > 0 else 0.0
        )

        if rel_improvement < 0.01:
            continue

        active_set.append(candidate_j)
        residual_current = residual_new
        xi.fill(0.0)
        xi[test_idx] = xi_test

    n_active = len(active_set)
    if n_active > 0:
        active_arr = np.array(active_set, dtype=np.int64)
        for j in active_arr:
            if abs(float(xi[j])) > 1e-15:
                if abs(xi[j] - lb[j]) < 1e-12 or abs(xi[j] - ub[j]) < 1e-12:
                    n_boundary_active += 1

    parts = [
        f"({coef:.6g})*{name}"
        for coef, name in zip(xi, feature_names)
        if abs(float(coef)) > 1e-15
    ]
    rhs = " + ".join(parts) if parts else "0"
    equation = f"dT/dt = {rhs}"

    metadata: dict = {
        "method": "incremental",
        "threshold": 0.0,
        "alpha": 0.0,
        "n_active": n_active,
        "kappa_theta": kappa_theta,
        "n_boundary_active": n_boundary_active,
        "residual_rmse": float(np.sqrt(np.mean((Tt_flat - Theta @ xi) ** 2))),
        "active_terms": [feature_names[j] for j in active_set],
    }

    return {"xi": xi, "equation": equation, "metadata": metadata}


# =============================================================================
# Function 4 — Sparse PDE discovery
# =============================================================================


def discover_pde_sparse(
    Tt_flat: NDArray[np.float64],
    Theta: NDArray[np.float64],
    feature_names: list[str],
    method: str = "stlsq",
    threshold: float = 0.01,
    alpha: float = 1e-3,
) -> dict:
    """Identify sparse PDE coefficients from candidate library.

    Parameters
    ----------
    Tt_flat : ndarray, shape (M,)
        Temporal derivative dT/dt, already boundary-excluded and
        flattened to 1D.
    Theta : ndarray, shape (M, n_terms)
        Normalized, boundary-excluded candidate library.
    feature_names : list of str
        Feature names matching Theta column order.
    method : str
        ``"stlsq"``: sequentially thresholded least squares.
        ``"lasso"``: L1-regularized regression (sklearn).
        ``"ridge"``: L2-regularized regression (sklearn, comparison).
        ``"constrained"``: physics-constrained regression via ``scipy.optimize.lsq_linear``.
        ``"incremental"``: incremental constrained forward selection.
    threshold : float
        Coefficient magnitude below which terms are zeroed out.
    alpha : float
        Regularization strength for Lasso and Ridge.

    Returns
    -------
    dict
        Keys:
        - ``xi``: ndarray, shape ``(n_terms,)``, discovered coefficients.
        - ``equation``: str, human-readable ``dT/dt = ...``.
        - ``metadata``: dict with ``method``, ``threshold``, ``alpha``,
          ``n_active``, ``kappa_theta``.
    """
    Tt_flat = np.asarray(Tt_flat, dtype=np.float64).ravel()
    Theta = np.asarray(Theta, dtype=np.float64)

    M, n_terms = Theta.shape
    if len(Tt_flat) != M:
        raise ValueError(
            f"Tt_flat length {len(Tt_flat)} != Theta rows {M}"
        )

    kappa_theta = float(np.linalg.cond(Theta))
    xi = np.zeros(n_terms, dtype=np.float64)
    n_boundary_active = 0

    if method == "stlsq":
        active = np.ones(n_terms, dtype=bool)

        for _iteration in range(3):
            active_idx = np.flatnonzero(active)
            if active_idx.size == 0:
                break
            Theta_active = Theta[:, active]
            coefs, _res, _rank, _sv = np.linalg.lstsq(
                Theta_active, Tt_flat, rcond=None,
            )
            xi_j = np.zeros(n_terms, dtype=np.float64)
            xi_j[active_idx] = coefs
            small = np.abs(xi_j) < threshold
            small[~active] = False
            if not np.any(small):
                xi = xi_j
                break
            active[small] = False
        else:
            # Final refit
            active_idx = np.flatnonzero(active)
            if active_idx.size > 0:
                Theta_active = Theta[:, active]
                coefs, _res, _rank, _sv = np.linalg.lstsq(
                    Theta_active, Tt_flat, rcond=None,
                )
                xi[active_idx] = coefs

    elif method == "lasso":
        from sklearn.linear_model import Lasso

        model = Lasso(alpha=alpha, max_iter=10000, fit_intercept=False)
        model.fit(Theta, Tt_flat)
        xi = model.coef_.astype(np.float64).copy()
        small = np.abs(xi) < threshold
        xi[small] = 0.0

    elif method == "ridge":
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=alpha, fit_intercept=False)
        model.fit(Theta, Tt_flat)
        xi = model.coef_.astype(np.float64).copy()

    elif method == "constrained":
        from scipy.optimize import lsq_linear

        lb = np.full(n_terms, -np.inf, dtype=np.float64)
        ub = np.full(n_terms, np.inf, dtype=np.float64)
        for j, name in enumerate(feature_names):
            if name in ("u*T_z", "T*T_z"):
                ub[j] = 0.0
            elif name in ("T_zz", "u*T_zz", "T*T_zz"):
                lb[j] = 0.0
            elif name in ("T", "u*T"):
                ub[j] = 0.0
            elif name in ("T_wall", "T_in"):
                lb[j] = 0.0
            elif name == "T_z":
                ub[j] = 0.0

        print(f"  Constrained bounds ({n_terms} terms):")
        for idx, name in enumerate(feature_names):
            lb_str = f"{lb[idx]:.0e}" if np.isfinite(lb[idx]) else "-inf"
            ub_str = f"{ub[idx]:.0e}" if np.isfinite(ub[idx]) else "+inf"
            print(f"    {name}: [{lb_str}, {ub_str}]")

        try:
            result = lsq_linear(Theta, Tt_flat, bounds=(lb, ub), method='trf')
            xi = result.x.astype(np.float64)

            mask_small = np.abs(xi) < threshold
            xi[mask_small] = 0.0

            active_mask = np.abs(xi) > 1e-15
            if np.any(active_mask):
                active_idx = np.flatnonzero(active_mask)
                Theta_active = Theta[:, active_idx]
                lb_a = lb[active_idx]
                ub_a = ub[active_idx]
                try:
                    result_refit = lsq_linear(
                        Theta_active, Tt_flat,
                        bounds=(lb_a, ub_a), method='trf',
                    )
                    xi_refit = np.zeros(n_terms, dtype=np.float64)
                    xi_refit[active_idx] = result_refit.x.astype(np.float64)
                    xi_refit[np.abs(xi_refit) < threshold] = 0.0
                    xi = xi_refit
                except Exception:
                    pass

            n_boundary_active = 0
            for j in range(n_terms):
                if abs(float(xi[j])) > 1e-15:
                    if abs(xi[j] - lb[j]) < 1e-12 or abs(xi[j] - ub[j]) < 1e-12:
                        n_boundary_active += 1

        except Exception as e:
            print(
                f"WARNING: lsq_linear failed: {e}. Falling back to unconstrained lstsq.",
                file=sys.stderr,
            )
            coefs, _res, _rank, _sv = np.linalg.lstsq(Theta, Tt_flat, rcond=None)
            xi = coefs.astype(np.float64)
            xi[np.abs(xi) < threshold] = 0.0
            n_boundary_active = 0

    elif method == "incremental":
        return _incremental_constrained_selection(
            Theta, Tt_flat, feature_names, max_terms=6,
        )

    else:
        raise ValueError(
            f"Unknown method {method!r}. "
            f"Use 'stlsq', 'lasso', 'ridge', 'constrained', or 'incremental'."
        )

    n_active = int(np.sum(np.abs(xi) > 1e-15))
    parts = [
        f"({coef:.6g})*{name}"
        for coef, name in zip(xi, feature_names)
        if abs(float(coef)) > 1e-15
    ]
    rhs = " + ".join(parts) if parts else "0"
    equation = f"dT/dt = {rhs}"

    metadata: dict = {
        "method": method,
        "threshold": threshold,
        "alpha": alpha,
        "n_active": n_active,
        "kappa_theta": kappa_theta,
    }
    if method == "constrained":
        metadata["n_boundary_active"] = n_boundary_active
        metadata["residual_rmse"] = float(np.sqrt(np.mean((Tt_flat - Theta @ xi) ** 2)))
    elif method == "incremental":
        metadata["n_boundary_active"] = n_boundary_active
        metadata["residual_rmse"] = float(np.sqrt(np.mean((Tt_flat - Theta @ xi) ** 2)))

    return {"xi": xi, "equation": equation, "metadata": metadata}


# =============================================================================
# Function 5 — Forward integration
# =============================================================================


def simulate_pde_ivp(
    z_cm: NDArray[np.float64],
    t_sec: NDArray[np.float64],
    xi: NDArray[np.float64],
    feature_names: list[str],
    T0: NDArray[np.float64],
    u_func,
    T_in_func,
    T_wall_func=None,
    method: str = "BDF",
) -> NDArray[np.float64]:
    """Forward-integrate the identified PDE using ``solve_ivp``.

    Solves the 1D PDE

        dT/dt = sum_k xi_k * phi_k(T, Tz, Tzz, u(t), T_in(t), T_wall(t))

    with Dirichlet boundary condition at the inlet (z = 0) and Neumann
    (zero gradient) at the outlet (z = L).

    Parameters
    ----------
    z_cm : ndarray, shape (nz,)
        Spatial grid in cm. Must be uniform with dz = 5 cm.
    t_sec : ndarray, shape (nt,)
        Time grid in seconds.
    xi : ndarray, shape (n_terms,)
        Discovered coefficient vector.
    feature_names : list of str
        Feature names matching the library column order.
    T0 : ndarray, shape (nz,)
        Initial temperature profile at t = 0 [deg C].
    u_func : callable
        ``u(t) -> float``, mass flow rate [kg/h] at time ``t``.
    T_in_func : callable
        ``T_in(t) -> float``, inlet temperature [deg C] at time ``t``.
    T_wall_func : callable or None
        ``T_wall(t) -> float``, wall temperature [deg C] at time ``t``.
        If None, defaults to ``lambda t: 0.0``.
    method : str
        Integration method for ``solve_ivp``. Default ``"BDF"``.

    Returns
    -------
    T_pred : ndarray, shape (nt, nz)
        Predicted temperature evolution.
    """
    from scipy.integrate import solve_ivp

    z_cm = np.asarray(z_cm, dtype=np.float64)
    t_sec = np.asarray(t_sec, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64).ravel()
    T0 = np.asarray(T0, dtype=np.float64).ravel()

    nz = len(z_cm)
    nt = len(t_sec)
    dz = float(z_cm[1] - z_cm[0])

    if T_wall_func is None:
        T_wall_func = lambda t: 0.0  # noqa: E731

    T0_bc = T0.copy()
    T0_bc[0] = float(T_in_func(float(t_sec[0])))
    T0_bc[-1] = T0_bc[-2]

    # Pre-compute dT_in/dt for Dirichlet enforcement
    _eps_t = max(1e-6, 1e-3 * float(np.mean(np.diff(t_sec)))) if nt > 1 else 1e-6

    def _Tin_dot(t_val: float) -> float:
        t1 = float(t_val) + _eps_t
        t0 = float(t_val) - _eps_t
        return (float(T_in_func(t1)) - float(T_in_func(t0))) / (2.0 * _eps_t)

    def _rhs(t_val: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        Tn = y.copy()
        Tin_val = float(T_in_func(float(t_val)))
        Tn[0] = Tin_val
        Tn[-1] = Tn[-2]

        Tz_local = np.zeros(nz, dtype=np.float64)
        Tzz_local = np.zeros(nz, dtype=np.float64)

        Tz_local[1:-1] = (Tn[2:] - Tn[:-2]) / (2.0 * dz)
        Tz_local[0] = (Tn[1] - Tn[0]) / dz
        Tz_local[-1] = (Tn[-1] - Tn[-2]) / dz

        Tzz_local[1:-1] = (Tn[2:] - 2.0 * Tn[1:-1] + Tn[:-2]) / (dz * dz)
        Tzz_local[0] = Tzz_local[1]
        Tzz_local[-1] = Tzz_local[-2]

        u_val = float(u_func(float(t_val)))
        Tw_val = float(T_wall_func(float(t_val)))

        dTdt = np.zeros(nz, dtype=np.float64)
        for idx, (coef, name) in enumerate(zip(xi, feature_names)):
            if abs(coef) < 1e-15:
                continue
            term = _eval_pde_feature(
                name, Tn, Tz_local, Tzz_local, u_val, Tin_val, Tw_val,
            )
            dTdt += coef * term

        dTdt[0] = _Tin_dot(float(t_val))
        dTdt[-1] = dTdt[-2]

        return dTdt

    sol = solve_ivp(
        fun=_rhs,
        t_span=(float(t_sec[0]), float(t_sec[-1])),
        y0=T0_bc,
        t_eval=t_sec,
        method=method,
        rtol=1e-6,
        atol=1e-3,
    )

    if not sol.success:
        print(
            f"simulate_pde_ivp: {method} integration warning: {sol.message}",
            file=sys.stderr,
        )

    T_pred = sol.y.T

    # Enforce BCs on output
    for n in range(T_pred.shape[0]):
        T_pred[n, 0] = float(T_in_func(float(t_sec[n])))
        T_pred[n, -1] = T_pred[n, -2]

    return T_pred


# =============================================================================
# Private helpers
# =============================================================================


def _eval_pde_feature(
    name: str,
    T: NDArray[np.float64],
    Tz: NDArray[np.float64],
    Tzz: NDArray[np.float64],
    u_val: float,
    T_in_val: float,
    T_wall_val: float,
) -> NDArray[np.float64]:
    """Evaluate a single PDE library feature at all spatial points.

    Parameters
    ----------
    name : str
        Feature name (e.g. ``"T_z"``, ``"u*T_z"``, ``"T^2"``).
    T, Tz, Tzz : ndarray, shape (nz,)
        Temperature and its spatial derivatives at current time.
    u_val : float
        Current mass flow value.
    T_in_val : float
        Current inlet temperature.
    T_wall_val : float
        Current wall temperature.

    Returns
    -------
    ndarray, shape (nz,)
        Feature evaluated at each spatial point.
    """
    if name == "T_z":
        return Tz
    elif name == "T_zz":
        return Tzz
    elif name == "u*T_z":
        return u_val * Tz
    elif name == "u*T_zz":
        return u_val * Tzz
    elif name == "T":
        return T
    elif name == "u*T":
        return u_val * T
    elif name == "T_wall":
        return np.full_like(T, T_wall_val)
    elif name == "T_in":
        return np.full_like(T, T_in_val)
    elif name == "1":
        return np.ones_like(T)
    elif name == "u":
        return np.full_like(T, u_val)
    elif name == "T^2":
        return T ** 2
    elif name == "T*T_z":
        return T * Tz
    elif name == "T*T_zz":
        return T * Tzz
    elif name == "T*T_wall":
        return T * T_wall_val
    else:
        raise ValueError(f"Unrecognized PDE feature name: {name!r}")


# =============================================================================
# Function 6 — Bootstrap uncertainty quantification
# =============================================================================


def _constrained_lsq_with_bounds(
    Theta_sub: NDArray[np.float64],
    Tt_sub: NDArray[np.float64],
    feature_names: list[str],
) -> NDArray[np.float64]:
    """Constrained least-squares solve with physics-informed sign bounds.

    Parameters
    ----------
    Theta_sub : ndarray, shape (M_sub, n_terms)
        Candidate library subset.
    Tt_sub : ndarray, shape (M_sub,)
        Temporal derivative subset.
    feature_names : list of str
        Feature names matching column order.

    Returns
    -------
    xi : ndarray, shape (n_terms,)
        Coefficient vector.
    """
    from scipy.optimize import lsq_linear

    n_terms = Theta_sub.shape[1]

    lb = np.full(n_terms, -np.inf, dtype=np.float64)
    ub = np.full(n_terms, np.inf, dtype=np.float64)
    for j, name in enumerate(feature_names):
        if name in ("u*T_z", "T*T_z"):
            ub[j] = 0.0
        elif name in ("T_zz", "u*T_zz", "T*T_zz"):
            lb[j] = 0.0
        elif name in ("T", "u*T"):
            ub[j] = 0.0
        elif name in ("T_wall", "T_in"):
            lb[j] = 0.0
        elif name == "T_z":
            ub[j] = 0.0

    try:
        result = lsq_linear(Theta_sub, Tt_sub, bounds=(lb, ub), method='trf')
        xi = result.x.astype(np.float64)
    except Exception:
        coefs, _res, _rank, _sv = np.linalg.lstsq(
            Theta_sub, Tt_sub, rcond=None,
        )
        xi = coefs.astype(np.float64)

    return xi


def bootstrap_pde(
    Tt_flat: NDArray[np.float64],
    Theta: NDArray[np.float64],
    feature_names: list[str],
    B: int = 100,
    subsample_frac: float = 0.75,
    method: str = "constrained",
    threshold: float = 0.01,
    seed: int = 42,
) -> dict:
    """Bootstrap ensemble of PDE-SINDy fits for uncertainty quantification.

    Runs the sparse regression ``B`` times on random subsamples of the
    data. Records which terms are active and their coefficients per
    bootstrap, then computes inclusion probabilities, stability
    classifications, and percentile confidence intervals.

    Parameters
    ----------
    Tt_flat : ndarray, shape (M,)
        Temporal derivative ``dT/dt``, flattened to 1D.
    Theta : ndarray, shape (M, n_terms)
        Candidate library matrix.
    feature_names : list of str
        Feature names matching Theta column order.
    B : int
        Number of bootstrap samples.
    subsample_frac : float
        Fraction of rows to sample without replacement per bootstrap.
    method : str
        Regression method: ``"constrained"`` (lsq_linear with bounds)
        or ``"ridge"`` (unconstrained least squares).
    threshold : float
        Coefficient magnitude below which terms are zeroed out post-fit.
    seed : int
        Seed for ``numpy.random.default_rng``.

    Returns
    -------
    dict
        Keys:
        - ``xi_mean``: ndarray, shape ``(n_terms,)``, mean coefficient.
        - ``xi_std``: ndarray, shape ``(n_terms,)``, coefficient std dev.
        - ``xi_ci_lower``: ndarray, shape ``(n_terms,)``, 5th percentile.
        - ``xi_ci_upper``: ndarray, shape ``(n_terms,)``, 95th percentile.
        - ``inclusion_prob``: ndarray, shape ``(n_terms,)``, fraction of
          bootstraps where each term was selected.
        - ``inclusion_stability``: list of str, per-term classification.
        - ``selected_terms_stable``: list of str, terms with P >= 0.80.
        - ``selected_terms_all``: list of str, terms with P > 0.0.
        - ``n_bootstraps``: int, number of bootstrap samples.
    """
    Tt_flat = np.asarray(Tt_flat, dtype=np.float64).ravel()
    Theta = np.asarray(Theta, dtype=np.float64)
    M = len(Tt_flat)
    n_terms = Theta.shape[1]

    n_subsample = max(2, int(M * subsample_frac))
    rng = np.random.default_rng(seed)
    idx_all = np.arange(M)

    xi_all = np.zeros((B, n_terms), dtype=np.float64)
    selected = np.zeros((B, n_terms), dtype=bool)

    for b in range(B):
        idx = np.sort(rng.choice(idx_all, n_subsample, replace=False))
        if method == "constrained":
            xi_b = _constrained_lsq_with_bounds(
                Theta[idx], Tt_flat[idx], feature_names,
            )
        else:
            xi_b = np.linalg.lstsq(Theta[idx], Tt_flat[idx], rcond=None)[0]
            xi_b = np.asarray(xi_b, dtype=np.float64)

        xi_b[np.abs(xi_b) < threshold] = 0.0
        xi_all[b] = xi_b
        selected[b] = np.abs(xi_b) > 1e-15
        if (b + 1) % 20 == 0:
            print(f"  E-SINDy bootstrap {b+1}/{B}", flush=True)

    xi_mean = xi_all.mean(axis=0)
    xi_std = xi_all.std(axis=0, ddof=1)
    xi_ci_lower = np.percentile(xi_all, 5.0, axis=0)
    xi_ci_upper = np.percentile(xi_all, 95.0, axis=0)
    inclusion_prob = selected.mean(axis=0)

    inclusion_stability: list[str] = []
    selected_terms_stable: list[str] = []
    selected_terms_all: list[str] = []
    for k in range(n_terms):
        P = inclusion_prob[k]
        if P >= 0.9:
            inclusion_stability.append("Stable")
        elif P >= 0.5:
            inclusion_stability.append("Frequent")
        elif P >= 0.1:
            inclusion_stability.append("Unstable")
        else:
            inclusion_stability.append("Rare")
        if P >= 0.80:
            selected_terms_stable.append(feature_names[k])
        if P > 0.0:
            selected_terms_all.append(feature_names[k])

    return {
        "xi_mean": xi_mean,
        "xi_std": xi_std,
        "xi_ci_lower": xi_ci_lower,
        "xi_ci_upper": xi_ci_upper,
        "inclusion_prob": inclusion_prob,
        "inclusion_stability": inclusion_stability,
        "selected_terms_stable": selected_terms_stable,
        "selected_terms_all": selected_terms_all,
        "n_bootstraps": B,
    }

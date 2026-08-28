"""Weak-form 2D Axisymmetric Cylindrical PDE-SINDy / WENDy for ALTAYR PBTES.

Implements the 2D (r, z) cylindrical weak-form PDE discovery pipeline:
  1. Compact polynomial test functions in cylindrical coordinates (r, z, t).
  2. Exact analytical test function derivatives (dpsi/dt, dpsi/dz, d^2psi/dz^2, Lap_r, Lap_tot).
  3. Radial axisymmetry enforcement (dphi_r/dr|_{r=0} = 0) and L'Hopital regularity.
  4. Cylindrical volume-time weak integration by parts eliminating finite differences on T.
  5. Weak linear system assembly G * xi = b with cylindrical volume metric dV dt = r dr dz dt.
  6. Constrained sparse regression (lsq_linear) enforcing physical sign bounds.

All quantities use explicit SI units: meters [m], seconds [s], Kelvin [K]
or degrees Celsius [deg C], mass flow rate [kg/s].
"""

import sys
from typing import Any, Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear

__all__ = [
    "generate_test_function_centers",
    "eval_test_functions_2d",
    "build_wendy_2d_linear_system",
    "discover_wendy_2d_sparse",
]


# =============================================================================
# 1. 1D Separable Polynomial Bump Functions & Exact Derivatives
# =============================================================================

def _eval_1d_bump(
    x_grid: NDArray[np.float64],
    x_c: float,
    w_x: float,
    p: int = 4,
    is_radial: bool = False,
) -> dict[str, NDArray[np.float64]]:
    """Evaluate a 1D compact polynomial bump function and its analytical derivatives.

    phi(x) = (1 - ((x - x_c)/w_x)^2)^p for |x - x_c| < w_x, else 0.

    Parameters
    ----------
    x_grid : ndarray, shape (N,)
        1D coordinate grid points.
    x_c : float
        Center position.
    w_x : float
        Half-width of compact support.
    p : int, default=4
        Polynomial degree (p >= 4 ensures C^2 continuity and vanishing boundary derivatives).
    is_radial : bool, default=False
        Whether this is the radial coordinate r with axisymmetry at r=0.

    Returns
    -------
    dict
        Keys: 'phi', 'dphi', 'd2phi', 'Lap_r' (if is_radial).
    """
    x = np.asarray(x_grid, dtype=np.float64)
    phi = np.zeros_like(x)
    dphi = np.zeros_like(x)
    d2phi = np.zeros_like(x)
    Lap_r = np.zeros_like(x) if is_radial else None

    if is_radial and abs(x_c) < 1e-12:
        # Axis-centered radial bump function: phi_r(r) = (1 - (r/w_r)^2)^p on [0, w_r]
        # Strictly even around r=0 -> dphi_r/dr|_{r=0} = 0.
        mask = (x >= 0.0) & (x < w_x)
        if np.any(mask):
            xi = x[mask] / w_x
            one_minus_xi2 = np.maximum(1.0 - xi ** 2, 0.0)

            phi[mask] = one_minus_xi2 ** p
            dphi[mask] = (-2.0 * p / w_x) * xi * (one_minus_xi2 ** (p - 1))
            d2phi[mask] = (2.0 * p / (w_x ** 2)) * (one_minus_xi2 ** (p - 2)) * ((2.0 * p - 1.0) * (xi ** 2) - 1.0)

            # Radial Laplacian: Lap_r = phi'' + (1/r)*phi'
            # For r=0: lim_{r->0} (1/r)*phi' = phi''(0) = -2*p / w_r^2 -> Lap_r(0) = 2*phi''(0) = -4*p / w_r^2
            # For r > 0: Lap_r(r) = -4*p / w_r^2 * (1 - xi^2)^(p-2) * (1 - p*xi^2)
            lap_vals = (-4.0 * p / (w_x ** 2)) * (one_minus_xi2 ** (p - 2)) * (1.0 - p * (xi ** 2))
            Lap_r[mask] = lap_vals
    else:
        # Standard compact bump function centered at x_c
        xi = (x - x_c) / w_x
        mask = np.abs(xi) < 1.0
        if np.any(mask):
            xi_m = xi[mask]
            one_minus_xi2 = np.maximum(1.0 - xi_m ** 2, 0.0)

            phi[mask] = one_minus_xi2 ** p
            dphi[mask] = (-2.0 * p / w_x) * xi_m * (one_minus_xi2 ** (p - 1))
            d2phi[mask] = (2.0 * p / (w_x ** 2)) * (one_minus_xi2 ** (p - 2)) * ((2.0 * p - 1.0) * (xi_m ** 2) - 1.0)

            if is_radial:
                # Radial Laplacian with non-zero r (support strictly in r > 0)
                r_vals = x[mask]
                r_safe = np.where(r_vals < 1e-12, 1e-12, r_vals)
                Lap_r[mask] = d2phi[mask] + (1.0 / r_safe) * dphi[mask]

    res = {"phi": phi, "dphi": dphi, "d2phi": d2phi}
    if is_radial:
        res["Lap_r"] = Lap_r
    return res


# =============================================================================
# 2. Test Function Grid Sampling & Evaluation
# =============================================================================

def generate_test_function_centers(
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
    K_test: int = 600,
    widths: Optional[NDArray[np.float64]] = None,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate multi-scale test function centers and widths within domain interior.

    Guarantees that test function supports remain strictly inside the domain boundaries:
    r in [0, R], z in [0, L], t in [0, t_f], with dedicated axis-centered bumps (r_c = 0).

    Parameters
    ----------
    r_grid : ndarray, shape (nr,)
        Radial coordinate grid [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinate grid [m].
    t_grid : ndarray, shape (nt,)
        Temporal coordinate grid [s].
    K_test : int, default=600
        Total number of test functions to generate.
    widths : ndarray, shape (n_scales, 3) or shape (3,), optional
        Test function half-widths [w_r, w_z, w_t]. If None, multi-scale defaults are used.
    seed : int, default=42
        Random seed for reproducible stratified sampling.

    Returns
    -------
    centers : ndarray, shape (K_test, 3)
        Array of centers (r_c, z_c, t_c).
    test_widths : ndarray, shape (K_test, 3)
        Array of half-widths (w_r, w_z, w_t) per test function.
    """
    R_max = float(r_grid[-1])
    L_max = float(z_grid[-1])
    t_min = float(t_grid[0])
    t_max = float(t_grid[-1])
    t_span = t_max - t_min

    if widths is None:
        # Multi-scale default widths: local (fine), intermediate, and global (coarse)
        # Cap temporal width at dynamic operational scales (<= 2 h = 7200 s) to preserve local transients
        t_w_cap = min(0.25 * t_span, 7200.0)
        base_scales = np.array([
            [0.30 * R_max, 0.18 * L_max, 0.35 * t_w_cap],
            [0.40 * R_max, 0.25 * L_max, 0.65 * t_w_cap],
            [0.50 * R_max, 0.32 * L_max, 1.00 * t_w_cap],
        ], dtype=np.float64)
    else:
        w_arr = np.asarray(widths, dtype=np.float64)
        base_scales = w_arr if w_arr.ndim == 2 else w_arr[np.newaxis, :]

    n_scales = len(base_scales)
    rng = np.random.default_rng(seed)

    centers = np.zeros((K_test, 3), dtype=np.float64)
    test_widths = np.zeros((K_test, 3), dtype=np.float64)

    # Allocate test functions evenly across width scales
    counts_per_scale = np.full(n_scales, K_test // n_scales, dtype=int)
    counts_per_scale[: K_test % n_scales] += 1

    idx = 0
    for s, count in enumerate(counts_per_scale):
        w_r, w_z, w_t = base_scales[s]
        n_axis = max(1, int(0.25 * count))  # 25% axis-centered (r_c = 0)
        n_interior = count - n_axis

        # 1. Axis-centered test functions (r_c = 0)
        if n_axis > 0:
            centers[idx : idx + n_axis, 0] = 0.0
            z_min_s, z_max_s = w_z * 1.05, L_max - w_z * 1.05
            t_min_s, t_max_s = t_min + w_t * 1.05, t_max - w_t * 1.05

            z_min_s = min(z_min_s, 0.5 * L_max)
            z_max_s = max(z_max_s, 0.5 * L_max)
            t_min_s = min(t_min_s, t_min + 0.5 * t_span)
            t_max_s = max(t_max_s, t_min + 0.5 * t_span)

            centers[idx : idx + n_axis, 1] = rng.uniform(z_min_s, z_max_s, n_axis)
            centers[idx : idx + n_axis, 2] = rng.uniform(t_min_s, t_max_s, n_axis)
            test_widths[idx : idx + n_axis] = [w_r, w_z, w_t]
            idx += n_axis

        # 2. Interior test functions (r_c in [w_r, R - w_r])
        if n_interior > 0:
            r_min_s, r_max_s = w_r * 1.02, R_max - w_r * 1.02
            if r_min_s >= r_max_s:
                # If width is large relative to R, center at mid-radius
                centers[idx : idx + n_interior, 0] = 0.5 * R_max
            else:
                centers[idx : idx + n_interior, 0] = rng.uniform(r_min_s, r_max_s, n_interior)

            z_min_s, z_max_s = w_z * 1.05, L_max - w_z * 1.05
            t_min_s, t_max_s = t_min + w_t * 1.05, t_max - w_t * 1.05

            z_min_s = min(z_min_s, 0.5 * L_max)
            z_max_s = max(z_max_s, 0.5 * L_max)
            t_min_s = min(t_min_s, t_min + 0.5 * t_span)
            t_max_s = max(t_max_s, t_min + 0.5 * t_span)

            centers[idx : idx + n_interior, 1] = rng.uniform(z_min_s, z_max_s, n_interior)
            centers[idx : idx + n_interior, 2] = rng.uniform(t_min_s, t_max_s, n_interior)
            test_widths[idx : idx + n_interior] = [w_r, w_z, w_t]
            idx += n_interior

    return centers, test_widths


def eval_test_functions_2d(
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
    centers: NDArray[np.float64],
    widths: NDArray[np.float64],
    p: int = 4,
) -> dict[str, Any]:
    """Evaluate 2D axisymmetric separable test functions and their analytical derivatives.

    Each 3D test function is separable: psi_k(r, z, t) = phi_r(r) * phi_z(z) * phi_t(t).

    Parameters
    ----------
    r_grid : ndarray, shape (nr,)
        Radial grid coordinates [m].
    z_grid : ndarray, shape (nz,)
        Axial grid coordinates [m].
    t_grid : ndarray, shape (nt,)
        Temporal grid coordinates [s].
    centers : ndarray, shape (K, 3)
        Centers (r_c, z_c, t_c) for each test function.
    widths : ndarray, shape (K, 3)
        Half-widths (w_r, w_z, w_t) for each test function.
    p : int, default=4
        Polynomial degree (p >= 4).

    Returns
    -------
    dict
        Decomposed 1D representations and metadata allowing ultra-fast evaluation.
        Keys: 'phi_r', 'dphi_r', 'd2phi_r', 'Lap_r_phi', 'phi_z', 'dphi_z', 'd2phi_z',
              'phi_t', 'dphi_t', 'centers', 'widths', 'p', 'K'.
    """
    K = len(centers)
    nr = len(r_grid)
    nz = len(z_grid)
    nt = len(t_grid)

    phi_r = np.zeros((K, nr), dtype=np.float64)
    dphi_r = np.zeros((K, nr), dtype=np.float64)
    d2phi_r = np.zeros((K, nr), dtype=np.float64)
    Lap_r_phi = np.zeros((K, nr), dtype=np.float64)

    phi_z = np.zeros((K, nz), dtype=np.float64)
    dphi_z = np.zeros((K, nz), dtype=np.float64)
    d2phi_z = np.zeros((K, nz), dtype=np.float64)

    phi_t = np.zeros((K, nt), dtype=np.float64)
    dphi_t = np.zeros((K, nt), dtype=np.float64)

    for k in range(K):
        r_c, z_c, t_c = centers[k]
        w_r, w_z, w_t = widths[k]

        # Radial bump & derivatives (with r=0 axisymmetry)
        r_res = _eval_1d_bump(r_grid, r_c, w_r, p=p, is_radial=True)
        phi_r[k] = r_res["phi"]
        dphi_r[k] = r_res["dphi"]
        d2phi_r[k] = r_res["d2phi"]
        Lap_r_phi[k] = r_res["Lap_r"]

        # Axial bump & derivatives
        z_res = _eval_1d_bump(z_grid, z_c, w_z, p=p, is_radial=False)
        phi_z[k] = z_res["phi"]
        dphi_z[k] = z_res["dphi"]
        d2phi_z[k] = z_res["d2phi"]

        # Temporal bump & derivatives
        t_res = _eval_1d_bump(t_grid, t_c, w_t, p=p, is_radial=False)
        phi_t[k] = t_res["phi"]
        dphi_t[k] = t_res["dphi"]

    return {
        "phi_r": phi_r,
        "dphi_r": dphi_r,
        "d2phi_r": d2phi_r,
        "Lap_r_phi": Lap_r_phi,
        "phi_z": phi_z,
        "dphi_z": dphi_z,
        "d2phi_z": d2phi_z,
        "phi_t": phi_t,
        "dphi_t": dphi_t,
        "centers": centers,
        "widths": widths,
        "p": p,
        "K": K,
        "r_grid": r_grid,
        "z_grid": z_grid,
        "t_grid": t_grid,
    }


def get_test_function_3d(
    test_funcs: dict[str, Any],
    k: int,
) -> dict[str, NDArray[np.float64]]:
    """Construct full 3D test function and derivatives for index k.

    Parameters
    ----------
    test_funcs : dict
        Output from eval_test_functions_2d.
    k : int
        Test function index.

    Returns
    -------
    dict
        Keys: 'psi', 'psi_t', 'psi_z', 'psi_zz', 'Lap_r', 'Lap_tot'.
        Each has shape (nt, nr, nz).
    """
    pr = test_funcs["phi_r"][k]
    pz = test_funcs["phi_z"][k]
    pt = test_funcs["phi_t"][k]

    dpr = test_funcs["dphi_r"][k]
    lr = test_funcs["Lap_r_phi"][k]
    dpz = test_funcs["dphi_z"][k]
    d2pz = test_funcs["d2phi_z"][k]
    dpt = test_funcs["dphi_t"][k]

    # Outer products (nt, nr, nz)
    psi = pt[:, np.newaxis, np.newaxis] * pr[np.newaxis, :, np.newaxis] * pz[np.newaxis, np.newaxis, :]
    psi_t = dpt[:, np.newaxis, np.newaxis] * pr[np.newaxis, :, np.newaxis] * pz[np.newaxis, np.newaxis, :]
    psi_z = pt[:, np.newaxis, np.newaxis] * pr[np.newaxis, :, np.newaxis] * dpz[np.newaxis, np.newaxis, :]
    psi_zz = pt[:, np.newaxis, np.newaxis] * pr[np.newaxis, :, np.newaxis] * d2pz[np.newaxis, np.newaxis, :]
    Lap_r = pt[:, np.newaxis, np.newaxis] * lr[np.newaxis, :, np.newaxis] * pz[np.newaxis, np.newaxis, :]
    Lap_tot = Lap_r + psi_zz

    return {
        "psi": psi,
        "psi_t": psi_t,
        "psi_z": psi_z,
        "psi_zz": psi_zz,
        "Lap_r": Lap_r,
        "Lap_tot": Lap_tot,
    }


# =============================================================================
# 3. Weak Linear System Assembly (Integration by Parts)
# =============================================================================

def _compute_cylindrical_volume_quadrature_weights_3d(
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute 3D cylindrical volume-time quadrature weight tensor W(t, r, z).

    Weight: dV dt = (2 / (R^2 * L)) * r * dr * dz * dt.
    Normalized such that sum(W) over space at any time snapshot is 1.0 * dt.

    Parameters
    ----------
    r_grid : ndarray, shape (nr,)
        Radial coordinate vector [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinate vector [m].
    t_grid : ndarray, shape (nt,)
        Temporal coordinate vector [s].

    Returns
    -------
    W_3d : ndarray, shape (nt, nr, nz)
        3D quadrature weights tensor.
    """
    nr = len(r_grid)
    nz = len(z_grid)
    nt = len(t_grid)

    dr = float(r_grid[1] - r_grid[0])
    dz = float(z_grid[1] - z_grid[0])
    dt_arr = np.zeros(nt, dtype=np.float64)

    if nt > 1:
        dt_arr[0] = 0.5 * (t_grid[1] - t_grid[0])
        dt_arr[-1] = 0.5 * (t_grid[-1] - t_grid[-2])
        dt_arr[1:-1] = 0.5 * (t_grid[2:] - t_grid[:-2])
    else:
        dt_arr[0] = 1.0

    R = float(r_grid[-1])
    L = float(z_grid[-1])

    w_r = np.full(nr, dr, dtype=np.float64)
    w_r[0] *= 0.5
    w_r[-1] *= 0.5

    w_z = np.full(nz, dz, dtype=np.float64)
    w_z[0] *= 0.5
    w_z[-1] *= 0.5

    norm_factor = 2.0 / (R ** 2 * L)
    w_spatial_2d = norm_factor * (w_r * r_grid)[:, np.newaxis] * w_z[np.newaxis, :]  # (nr, nz)

    # 3D tensor product (nt, nr, nz)
    W_3d = dt_arr[:, np.newaxis, np.newaxis] * w_spatial_2d[np.newaxis, :, :]
    return W_3d


def build_wendy_2d_linear_system(
    T_2d: NDArray[np.float64],
    u: NDArray[np.float64],
    Tin: NDArray[np.float64],
    Twall: NDArray[np.float64],
    r_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    t_grid: NDArray[np.float64],
    test_funcs: Optional[dict[str, Any]] = None,
    K_test: int = 600,
    widths: Optional[NDArray[np.float64]] = None,
    include_dispersion_products: bool = True,
) -> dict[str, Any]:
    """Construct weak-form 2D PDE-SINDy linear system G * xi = b via integration by parts.

    Eliminates all finite-difference spatial and temporal derivatives on experimental
    temperature data T(r, z, t) for all linear and derivative library columns.

    Parameters
    ----------
    T_2d : ndarray, shape (nt, nr, nz)
        2D temperature evolution.
    u : ndarray, shape (nt,)
        Mass flow rate [kg/s].
    Tin : ndarray, shape (nt,)
        Inlet fluid temperature [deg C] or [K].
    Twall : ndarray, shape (nt,)
        Wall temperature [deg C] or [K].
    r_grid : ndarray, shape (nr,)
        Radial coordinate vector [m].
    z_grid : ndarray, shape (nz,)
        Axial coordinate vector [m].
    t_grid : ndarray, shape (nt,)
        Temporal coordinate vector [s].
    test_funcs : dict, optional
        Precomputed test functions from eval_test_functions_2d.
    K_test : int, default=600
        Number of test functions if generating automatically.
    widths : ndarray, optional
        Custom test function widths.
    include_dispersion_products : bool, default=True
        Whether to include nonlinear dispersion products T*T_zz and T*Lap_r.

    Returns
    -------
    dict
        Keys: 'G_mat', 'G_raw', 'b_vec', 'feature_names', 'col_norms', 'kappa',
              'test_funcs', 'centers', 'widths'.
    """
    T = np.asarray(T_2d, dtype=np.float64)
    nt, nr, nz = T.shape
    u_vec = np.asarray(u, dtype=np.float64)
    Tin_vec = np.asarray(Tin, dtype=np.float64)
    Tw_vec = np.asarray(Twall, dtype=np.float64)

    # 1. Generate or use provided test functions
    if test_funcs is None:
        centers, w_test = generate_test_function_centers(
            r_grid, z_grid, t_grid, K_test=K_test, widths=widths
        )
        test_funcs = eval_test_functions_2d(
            r_grid, z_grid, t_grid, centers, w_test, p=4
        )

    K = test_funcs["K"]
    W_3d = _compute_cylindrical_volume_quadrature_weights_3d(r_grid, z_grid, t_grid)

    feature_names = [
        "1",
        "T",
        "T_z",
        "u*T_z",
        "T_zz",
        "Lap_r",
        "Lap_tot",
        "T^2",
        "Tin",
        "Twall",
        "u*(Tin-T)",
        "Twall-T",
        "T*Twall",
        "u",
    ]
    if include_dispersion_products:
        feature_names.extend(["T*T_zz", "T*Lap_r"])

    n_features = len(feature_names)
    G_raw = np.zeros((K, n_features), dtype=np.float64)
    b_vec = np.zeros(K, dtype=np.float64)

    # Pre-broadcast boundary & input fields
    u_3d = u_vec[:, np.newaxis, np.newaxis]
    Tin_3d = Tin_vec[:, np.newaxis, np.newaxis]
    Tw_3d = Tw_vec[:, np.newaxis, np.newaxis]

    # Precompute effective T_zz and Lap_r fields for nonlinear product terms if needed
    if include_dispersion_products:
        from src.sindy_pde_2d import compute_cylindrical_derivatives
        d_eff = compute_cylindrical_derivatives(T, r_grid, z_grid, t_grid, smooth=False)
        Tzz_eff = d_eff["Tzz"]
        Lapr_eff = d_eff["Lap_r"]

    # 2. Evaluate Weak Integrals over Test Function Supports
    for k in range(K):
        pr = test_funcs["phi_r"][k]
        pz = test_funcs["phi_z"][k]
        pt = test_funcs["phi_t"][k]

        lr = test_funcs["Lap_r_phi"][k]
        dpz = test_funcs["dphi_z"][k]
        d2pz = test_funcs["d2phi_z"][k]
        dpt = test_funcs["dphi_t"][k]

        # Find support bounding boxes for maximum execution speed
        t_mask = pt > 0.0
        r_mask = pr > 0.0
        z_mask = pz > 0.0

        if not (np.any(t_mask) and np.any(r_mask) and np.any(z_mask)):
            continue

        # Slice sub-volumes
        T_sub = T[np.ix_(t_mask, r_mask, z_mask)]
        W_sub = W_3d[np.ix_(t_mask, r_mask, z_mask)]

        u_s = u_3d[t_mask, :, :]
        Tin_s = Tin_3d[t_mask, :, :]
        Tw_s = Tw_3d[t_mask, :, :]

        pr_s = pr[r_mask]
        pz_s = pz[z_mask]
        pt_s = pt[t_mask]

        lr_s = lr[r_mask]
        dpz_s = dpz[z_mask]
        d2pz_s = d2pz[z_mask]
        dpt_s = dpt[t_mask]

        # 3D test functions on active support
        psi_sub = pt_s[:, np.newaxis, np.newaxis] * pr_s[np.newaxis, :, np.newaxis] * pz_s[np.newaxis, np.newaxis, :]
        psi_t_sub = dpt_s[:, np.newaxis, np.newaxis] * pr_s[np.newaxis, :, np.newaxis] * pz_s[np.newaxis, np.newaxis, :]
        psi_z_sub = pt_s[:, np.newaxis, np.newaxis] * pr_s[np.newaxis, :, np.newaxis] * dpz_s[np.newaxis, np.newaxis, :]
        psi_zz_sub = pt_s[:, np.newaxis, np.newaxis] * pr_s[np.newaxis, :, np.newaxis] * d2pz_s[np.newaxis, np.newaxis, :]
        lapr_sub = pt_s[:, np.newaxis, np.newaxis] * lr_s[np.newaxis, :, np.newaxis] * pz_s[np.newaxis, np.newaxis, :]
        laptot_sub = lapr_sub + psi_zz_sub

        W_psi = W_sub * psi_sub

        # Target Vector: b_k = - \int T * (dpsi_k/dt) * dV dt
        b_vec[k] = -float(np.sum(T_sub * (W_sub * psi_t_sub)))

        # Feature Columns via Integration by Parts
        # 1: \int psi_k * dV dt
        G_raw[k, 0] = float(np.sum(W_psi))
        # T: \int T * psi_k * dV dt
        G_raw[k, 1] = float(np.sum(T_sub * W_psi))
        # T_z: - \int T * (dpsi_k/dz) * dV dt
        G_raw[k, 2] = -float(np.sum(T_sub * (W_sub * psi_z_sub)))
        # u*T_z: - \int u(t) * T * (dpsi_k/dz) * dV dt
        G_raw[k, 3] = -float(np.sum(u_s * T_sub * (W_sub * psi_z_sub)))
        # T_zz: \int T * (d^2psi_k/dz^2) * dV dt
        G_raw[k, 4] = float(np.sum(T_sub * (W_sub * psi_zz_sub)))
        # Lap_r: \int T * (Lap_r psi_k) * dV dt
        G_raw[k, 5] = float(np.sum(T_sub * (W_sub * lapr_sub)))
        # Lap_tot: \int T * (Lap_tot psi_k) * dV dt
        G_raw[k, 6] = float(np.sum(T_sub * (W_sub * laptot_sub)))
        # T^2: \int T^2 * psi_k * dV dt
        G_raw[k, 7] = float(np.sum((T_sub ** 2) * W_psi))
        # Tin: \int Tin(t) * psi_k * dV dt
        G_raw[k, 8] = float(np.sum(Tin_s * W_psi))
        # Twall: \int Twall(t) * psi_k * dV dt
        G_raw[k, 9] = float(np.sum(Tw_s * W_psi))
        # u*(Tin-T): \int u(t) * (Tin - T) * psi_k * dV dt
        G_raw[k, 10] = float(np.sum(u_s * (Tin_s - T_sub) * W_psi))
        # Twall-T: \int (Twall - T) * psi_k * dV dt
        G_raw[k, 11] = float(np.sum((Tw_s - T_sub) * W_psi))
        # T*Twall: \int T * Twall * psi_k * dV dt
        G_raw[k, 12] = float(np.sum(T_sub * Tw_s * W_psi))
        # u: \int u(t) * psi_k * dV dt
        G_raw[k, 13] = float(np.sum(u_s * W_psi))

        if include_dispersion_products:
            # T*T_zz: \int T * Tzz_eff * psi_k * dV dt
            Tzz_s = Tzz_eff[np.ix_(t_mask, r_mask, z_mask)]
            G_raw[k, 14] = float(np.sum(T_sub * Tzz_s * W_psi))
            # T*Lap_r: \int T * Lapr_eff * psi_k * dV dt
            Lapr_s = Lapr_eff[np.ix_(t_mask, r_mask, z_mask)]
            G_raw[k, 15] = float(np.sum(T_sub * Lapr_s * W_psi))

    # 3. Column Normalization & Conditioning
    col_norms = np.linalg.norm(G_raw, axis=0)
    col_norms_safe = np.where(col_norms < 1e-12, 1.0, col_norms)
    G_mat = G_raw / col_norms_safe[np.newaxis, :]
    
    s_vals = np.linalg.svd(G_mat, compute_uv=False)
    s_pos = s_vals[s_vals > 1e-10]
    effective_kappa = float(s_vals[0] / s_pos[-1]) if len(s_pos) > 0 else float("inf")
    kappa = float(np.linalg.cond(G_mat))

    return {
        "G_mat": G_mat,
        "G_raw": G_raw,
        "b_vec": b_vec,
        "feature_names": feature_names,
        "col_norms": col_norms_safe,
        "kappa": kappa,
        "effective_kappa": effective_kappa,
        "singular_values": s_vals,
        "test_funcs": test_funcs,
        "centers": test_funcs["centers"],
        "widths": test_funcs["widths"],
    }


# =============================================================================
# 4. Constrained Sparse Weak Solver
# =============================================================================

def _get_wendy_2d_bounds(
    feature_names: list[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return physical lower and upper sign bounds for 2D weak library features."""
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


def discover_wendy_2d_sparse(
    G_mat: NDArray[np.float64],
    b_vec: NDArray[np.float64],
    feature_names: list[str],
    col_norms: Optional[NDArray[np.float64]] = None,
    threshold: float = 1e-3,
    physical_bounds: Optional[tuple[NDArray[np.float64], NDArray[np.float64]]] = None,
) -> dict[str, Any]:
    """Identify sparse 2D PDE governing equations from weak linear system.

    Parameters
    ----------
    G_mat : ndarray, shape (K, n_terms)
        Normalized candidate feature matrix.
    b_vec : ndarray, shape (K,)
        Weak-form target derivative vector.
    feature_names : list of str
        Names of candidate library features.
    col_norms : ndarray, shape (n_terms,), optional
        Column scaling norms for restoring physical coefficient units.
    threshold : float, default=1e-3
        Hard thresholding cutoff on normalized coefficients.
    physical_bounds : tuple of (lb, ub), optional
        Physical sign constraints on normalized coefficients.

    Returns
    -------
    dict
        Keys: 'xi', 'xi_raw', 'equation', 'metadata', 'active_features'.
    """
    n_terms = G_mat.shape[1]
    if physical_bounds is None:
        lb, ub = _get_wendy_2d_bounds(feature_names)
    else:
        lb, ub = physical_bounds

    # Initial constrained least-squares
    try:
        res = lsq_linear(G_mat, b_vec, bounds=(lb, ub), method="trf")
        xi_norm = res.x.astype(np.float64)
    except Exception:
        xi_norm = np.linalg.lstsq(G_mat, b_vec, rcond=None)[0].astype(np.float64)

    # Sparsity Thresholding & Refit
    active = np.abs(xi_norm) >= threshold
    if np.any(active):
        active_idx = np.flatnonzero(active)
        try:
            res_refit = lsq_linear(
                G_mat[:, active_idx], b_vec,
                bounds=(lb[active_idx], ub[active_idx]), method="trf"
            )
            xi_refit = np.zeros(n_terms, dtype=np.float64)
            xi_refit[active_idx] = res_refit.x
            xi_norm = xi_refit
        except Exception:
            pass

    xi_norm[np.abs(xi_norm) < threshold] = 0.0
    active_mask = np.abs(xi_norm) > 1e-15
    active_terms = [feature_names[j] for j in range(n_terms) if active_mask[j]]

    # Physical scaling
    if col_norms is not None:
        col_safe = np.where(col_norms < 1e-12, 1.0, col_norms)
        xi_phys = xi_norm / col_safe
    else:
        xi_phys = xi_norm.copy()

    parts = [
        f"({coef:.6g})*{name}"
        for coef, name in zip(xi_phys, feature_names)
        if abs(float(coef)) > 1e-15
    ]
    equation = "dT/dt = " + (" + ".join(parts) if parts else "0")

    metadata = {
        "n_active": int(np.sum(active_mask)),
        "active_terms": active_terms,
        "residual_rmse": float(np.sqrt(np.mean((b_vec - G_mat @ xi_norm) ** 2))),
        "kappa": float(np.linalg.cond(G_mat)),
    }

    return {
        "xi": xi_phys,
        "xi_norm": xi_norm,
        "equation": equation,
        "metadata": metadata,
        "active_features": active_terms,
        "feature_names": feature_names,
    }

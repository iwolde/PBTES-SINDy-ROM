"""SINDy on POD modal coefficients for ALTAYR PBTES.

Identifies coupled ODE systems of the form

    da_j/dt = f_j(a_1, ..., a_r, u, T_in)

governing the temporal POD coefficients, using sparse regression
(STLSQ) on a polynomial candidate library. The spatial structure is
encoded in the POD modes and never enters the ODE.

Reference
---------
context/sindy_modal_plan.md (Phase 6 Plan)
METHODOLOGY.md (D9-D15)
"""

__all__ = [
    "build_integrated_library",
    "build_modal_library",
    "build_pruned_physical_library",
    "bootstrap_sindy",
    "discover_modal_ode",
    "discover_modal_ode_pipeline",
    "normalize_modal_space",
    "refine_trajectory_ode",
    "rescale_coefficients",
    "simulate_modal_ode",
    "verify_ode_stability",
]

import re
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

# =============================================================================
# Public API — Library construction
# =============================================================================


def build_modal_library(
    coeffs: NDArray[np.float64],
    u: NDArray[np.float64],
    T_in: NDArray[np.float64],
    poly_order: int = 3,
    input_order: int = 2,
    include_cross_terms: bool = True,
    include_constant: bool = True,
) -> tuple[NDArray[np.float64], list[str]]:
    """Build candidate function library Theta for modal-coefficient SINDy.

    Parameters
    ----------
    coeffs : ndarray, shape (nt, r)
        POD temporal coefficients a_j(t).  Row ``t``, column ``j``
        (0-indexed internal index; displayed as ``a_{j+1}`` in names).
    u : ndarray, shape (nt,)
        Mass flow rate [kg/h] at each time step.
    T_in : ndarray, shape (nt,)
        Inlet temperature [deg C] at each time step.
    poly_order : int
        Maximum polynomial order for modal coefficient terms
        (``a_j``, ``a_j^k``, ``a_i * a_j``, ...).
    input_order : int
        Maximum polynomial order for input terms
        (``u^k``, ``T_in^k``).
    include_cross_terms : bool
        If True (default), include ``a_i * a_j`` and ``a_i^2 * a_j``
        terms for i != j.
    include_constant : bool
        If True (default), include a constant column ``1``.

    Returns
    -------
    Theta : ndarray, shape (nt, n_terms)
        Candidate function library matrix.
    feature_names : list of str, length n_terms
        Human-readable names in the same order as Theta columns.
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    T_in = np.asarray(T_in, dtype=np.float64)

    nt, r = coeffs.shape
    if u.shape != (nt,):
        raise ValueError(f"u shape {u.shape}, expected ({nt},)")
    if T_in.shape != (nt,):
        raise ValueError(f"T_in shape {T_in.shape}, expected ({nt},)")

    columns: list[NDArray[np.float64]] = []
    names: list[str] = []

    # ---- Category A: modal polynomials ----
    for j in range(1, r + 1):
        for k in range(1, poly_order + 1):
            columns.append(coeffs[:, j - 1] ** k)
            names.append(f"a_{j}^{k}" if k > 1 else f"a_{j}")

    # ---- Category B: cross-terms ----
    if include_cross_terms and r >= 2:
        # a_i * a_j  (i < j)
        for i in range(1, r + 1):
            for jj in range(i + 1, r + 1):
                columns.append(coeffs[:, i - 1] * coeffs[:, jj - 1])
                names.append(f"a_{i}*a_{jj}")

        # a_i^2 * a_j  (i != j)
        for i in range(1, r + 1):
            for jj in range(1, r + 1):
                if i == jj:
                    continue
                columns.append(coeffs[:, i - 1] ** 2 * coeffs[:, jj - 1])
                names.append(f"a_{i}^2*a_{jj}")

    # ---- Category C: input-modal coupling ----
    for j in range(1, r + 1):
        aj = coeffs[:, j - 1]
        columns.append(aj * u)
        names.append(f"a_{j}*u")
        columns.append(aj * T_in)
        names.append(f"a_{j}*T_in")
        if input_order >= 2:
            columns.append(aj * u ** 2)
            names.append(f"a_{j}*u^2")
            columns.append(aj * T_in ** 2)
            names.append(f"a_{j}*T_in^2")
            columns.append(aj * u * T_in)
            names.append(f"a_{j}*u*T_in")

    # ---- Category D: pure inputs ----
    columns.append(u)
    names.append("u")
    columns.append(T_in)
    names.append("T_in")
    if input_order >= 2:
        columns.append(u ** 2)
        names.append("u^2")
        columns.append(T_in ** 2)
        names.append("T_in^2")
        columns.append(u * T_in)
        names.append("u*T_in")

    # ---- Category E: constant ----
    if include_constant:
        columns.append(np.ones(nt, dtype=np.float64))
        names.append("1")

    Theta = np.column_stack(columns)
    return Theta, names


# =============================================================================
# Public API — Pruned physical library (Phase 1A)
# =============================================================================


def build_pruned_physical_library(
    coeffs: NDArray[np.float64],
    u: NDArray[np.float64],
    T_in: NDArray[np.float64],
    T_wall: NDArray[np.float64],
    include_cross_terms: bool = True,
) -> tuple[NDArray[np.float64], list[str]]:
    """Build physically-grounded candidate library for POD-SINDy.

    All terms derived from Galerkin projection of the 1D
    advection-dispersion PDE onto POD basis, plus empirical off-diagonal
    quadratic closures (a_i*a_j, i < j).  Diagonal self-products
    (a_i*a_i) are excluded to reduce collinearity with linear terms.
    All inputs are z-score normalized before library construction.

    Library sizes with ``include_cross_terms=True``:
    r=3 -> 17 terms, r=5 -> 30 terms.

    Library sizes with ``include_cross_terms=False``:
    r=3 -> 14 terms, r=5 -> 20 terms.

    Parameters
    ----------
    coeffs : ndarray, shape (nt, r)
        POD temporal coefficients a_k(t).
    u : ndarray, shape (nt,)
        Mass flow rate [kg/h] at each time step.
    T_in : ndarray, shape (nt,)
        Inlet temperature [deg C] at each time step.
    T_wall : ndarray, shape (nt,)
        Spatially-averaged surface wall temperature [deg C].
    include_cross_terms : bool
        If True (default), include Category 2 a_i*a_j cross-terms.
        If False, skip all quadratic cross-terms (minimal
        Galerkin-consistent library with only linear + bilinear
        input coupling + wall loss forcing).

    Returns
    -------
    Theta : ndarray, shape (nt, n_terms)
        Candidate function library matrix.
    feature_names : list of str
        Human-readable names in the same order as Theta columns.
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    T_in = np.asarray(T_in, dtype=np.float64)
    T_wall = np.asarray(T_wall, dtype=np.float64)

    nt, r = coeffs.shape
    if u.shape != (nt,):
        raise ValueError(f"u shape {u.shape}, expected ({nt},)")
    if T_in.shape != (nt,):
        raise ValueError(f"T_in shape {T_in.shape}, expected ({nt},)")
    if T_wall.shape != (nt,):
        raise ValueError(f"T_wall shape {T_wall.shape}, expected ({nt},)")

    # Z-score normalize all inputs
    u_mean = float(np.mean(u))
    u_std = float(np.std(u))
    if u_std < 1e-12:
        u_std = 1.0
    u_hat = (u - u_mean) / u_std

    T_in_mean = float(np.mean(T_in))
    T_in_std = float(np.std(T_in))
    if T_in_std < 1e-12:
        T_in_std = 1.0
    T_in_hat = (T_in - T_in_mean) / T_in_std

    T_wall_mean = float(np.mean(T_wall))
    T_wall_std = float(np.std(T_wall))
    if T_wall_std < 1e-12:
        T_wall_std = 1.0
    T_wall_hat = (T_wall - T_wall_mean) / T_wall_std

    columns: list[NDArray[np.float64]] = []
    names: list[str] = []

    # Category 1 — Linear modal terms: a_1, a_2, ..., a_r
    for j in range(1, r + 1):
        columns.append(coeffs[:, j - 1])
        names.append(f"a_{j}")

    # Category 2 — Off-diagonal quadratic cross-terms a_i * a_j (i < j)
    if include_cross_terms:
        for i in range(1, r + 1):
            for jj in range(i + 1, r + 1):
                columns.append(coeffs[:, i - 1] * coeffs[:, jj - 1])
                names.append(f"a_{i}*a_{jj}")

    # Category 3 — Bilinear input-state coupling: u*a_j
    for j in range(1, r + 1):
        columns.append(u_hat * coeffs[:, j - 1])
        names.append(f"u*a_{j}")

    # Category 4 — Bilinear input coupling: u*T_in
    columns.append(u_hat * T_in_hat)
    names.append("u*T_in")

    # Category 5 — Pure input: u
    columns.append(u_hat)
    names.append("u")

    # Category 6 — Pure input: T_in
    columns.append(T_in_hat)
    names.append("T_in")

    # Category 7 — Wall loss forcing: T_wall
    columns.append(T_wall_hat)
    names.append("T_wall")

    # Category 8 — State-wall interaction: a_j*T_wall
    for j in range(1, r + 1):
        columns.append(coeffs[:, j - 1] * T_wall_hat)
        names.append(f"a_{j}*T_wall")

    # Category 9 — Constant term
    columns.append(np.ones(nt, dtype=np.float64))
    names.append("1")

    Theta = np.column_stack(columns)
    return Theta, names


def normalize_modal_space(
    coeffs: NDArray[np.float64],
    singular_values: NDArray[np.float64],
    u: NDArray[np.float64],
    T_in: NDArray[np.float64],
    T_wall: NDArray[np.float64],
    scaling: str = "zscore",
) -> dict:
    """Normalize modal coefficients by singular values and scale inputs.

    Modal coefficients are always divided by singular values sigma_k.
    Inputs (u, T_in, T_wall) are scaled according to ``scaling``:

    - ``"zscore"`` (default): mean-center and scale by standard deviation.
      Returns keys ``u_mean``, ``u_std``, etc.
    - ``"robust"``: median-center and scale by interquartile range (IQR).
      Returns keys ``u_median``, ``u_iqr``, etc.

    Parameters
    ----------
    coeffs : ndarray, shape (nt, r)
        POD temporal coefficients a_k(t).
    singular_values : ndarray, shape (r,)
        sigma_k from SVD diagonal.
    u : ndarray, shape (nt,)
        Mass flow rate [kg/h].
    T_in : ndarray, shape (nt,)
        Inlet temperature [deg C].
    T_wall : ndarray, shape (nt,)
        Spatially-averaged surface wall temperature [deg C].
    scaling : str
        Input scaling method: ``"zscore"`` or ``"robust"``.

    Returns
    -------
    dict with keys:
        coeffs_tilde : ndarray, shape (nt, r)
        u_hat : ndarray, shape (nt,)
        T_in_hat : ndarray, shape (nt,)
        T_wall_hat : ndarray, shape (nt,)
        sigma_k : ndarray, shape (r,)
        Scaling-dependent keys: ``u_mean``/``u_std`` or
        ``u_median``/``u_iqr`` (same for T_in and T_wall).
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    singular_values = np.asarray(singular_values, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    T_in = np.asarray(T_in, dtype=np.float64)
    T_wall = np.asarray(T_wall, dtype=np.float64)

    r = coeffs.shape[1]
    if singular_values.shape != (r,):
        raise ValueError(
            f"singular_values shape {singular_values.shape}, "
            f"expected ({r},)"
        )

    coeffs_tilde = coeffs / singular_values[np.newaxis, :]

    if scaling == "robust":
        u_median = float(np.median(u))
        u_iqr = float(np.percentile(u, 75) - np.percentile(u, 25))
        if u_iqr < 1e-8:
            u_iqr = 1.0
        u_hat = (u - u_median) / u_iqr

        T_in_median = float(np.median(T_in))
        T_in_iqr = float(np.percentile(T_in, 75) - np.percentile(T_in, 25))
        if T_in_iqr < 1e-8:
            T_in_iqr = 1.0
        T_in_hat = (T_in - T_in_median) / T_in_iqr

        T_wall_median = float(np.median(T_wall))
        T_wall_iqr = float(np.percentile(T_wall, 75) - np.percentile(T_wall, 25))
        if T_wall_iqr < 1e-8:
            T_wall_iqr = 1.0
        T_wall_hat = (T_wall - T_wall_median) / T_wall_iqr

        return {
            "coeffs_tilde": coeffs_tilde,
            "u_hat": u_hat,
            "T_in_hat": T_in_hat,
            "T_wall_hat": T_wall_hat,
            "sigma_k": singular_values,
            "u_median": u_median,
            "u_iqr": u_iqr,
            "T_in_median": T_in_median,
            "T_in_iqr": T_in_iqr,
            "T_wall_median": T_wall_median,
            "T_wall_iqr": T_wall_iqr,
        }
    else:
        u_mean = float(np.mean(u))
        u_std = float(np.std(u))
        if u_std < 1e-12:
            u_std = 1.0
        u_hat = (u - u_mean) / u_std

        T_in_mean = float(np.mean(T_in))
        T_in_std = float(np.std(T_in))
        if T_in_std < 1e-12:
            T_in_std = 1.0
        T_in_hat = (T_in - T_in_mean) / T_in_std

        T_wall_mean = float(np.mean(T_wall))
        T_wall_std = float(np.std(T_wall))
        if T_wall_std < 1e-12:
            T_wall_std = 1.0
        T_wall_hat = (T_wall - T_wall_mean) / T_wall_std

        return {
            "coeffs_tilde": coeffs_tilde,
            "u_hat": u_hat,
            "T_in_hat": T_in_hat,
            "T_wall_hat": T_wall_hat,
            "sigma_k": singular_values,
            "u_mean": u_mean,
            "u_std": u_std,
            "T_in_mean": T_in_mean,
            "T_in_std": T_in_std,
            "T_wall_mean": T_wall_mean,
            "T_wall_std": T_wall_std,
        }


# ---------------------------------------------------------------------------
# Regex patterns for feature name parsing in rescale_coefficients
# ---------------------------------------------------------------------------
_PAT_LINEAR = re.compile(r"^a_(\d+)$")
_PAT_QUAD = re.compile(r"^a_(\d+)\*a_(\d+)$")
_PAT_U_A = re.compile(r"^u\*a_(\d+)$")
_PAT_A_TWALL = re.compile(r"^a_(\d+)\*T_wall$")


def _get_rescaling_factors(
    name: str,
    sigma_k: NDArray[np.float64],
    u_std: float,
    T_in_std: float,
    T_wall_std: float,
) -> NDArray[np.float64]:
    """Compute per-mode rescaling factors for a single feature name.

    Returns array of shape (r,) with multiplicative factor for each
    target mode k.
    """
    r = len(sigma_k)
    factors = np.empty(r, dtype=np.float64)

    # Constant term
    if name == "1":
        factors[:] = sigma_k
        return factors

    # Linear modal term: a_m
    ml = _PAT_LINEAR.match(name)
    if ml is not None:
        m = int(ml.group(1)) - 1
        sigma_m = sigma_k[m]
        factors[:] = sigma_k / sigma_m
        return factors

    # Quadratic product: a_i * a_j
    mq = _PAT_QUAD.match(name)
    if mq is not None:
        i = int(mq.group(1)) - 1
        j = int(mq.group(2)) - 1
        factors[:] = sigma_k / (sigma_k[i] * sigma_k[j])
        return factors

    # Input coupling: u * a_m
    mu = _PAT_U_A.match(name)
    if mu is not None:
        m = int(mu.group(1)) - 1
        factors[:] = sigma_k / (u_std * sigma_k[m])
        return factors

    # Bilinear input coupling: u * T_in
    if name == "u*T_in":
        factors[:] = sigma_k / (u_std * T_in_std)
        return factors

    # Pure input: u
    if name == "u":
        factors[:] = sigma_k / u_std
        return factors

    # Pure input: T_in
    if name == "T_in":
        factors[:] = sigma_k / T_in_std
        return factors

    # Wall loss: T_wall
    if name == "T_wall":
        factors[:] = sigma_k / T_wall_std
        return factors

    # State-wall interaction: a_m * T_wall
    mt = _PAT_A_TWALL.match(name)
    if mt is not None:
        m = int(mt.group(1)) - 1
        factors[:] = sigma_k / (T_wall_std * sigma_k[m])
        return factors

    raise ValueError(f"Unknown feature name for rescaling: {name!r}")


def rescale_coefficients(
    Xi_tilde: NDArray[np.float64],
    sigma_k: NDArray[np.float64],
    norm_dict: dict,
    feature_names: list[str],
) -> NDArray[np.float64]:
    """Convert coefficients from normalized space to physical simulation space.

    Applies exact product rescaling rules from Section 3.2 of the
    methodology document.  Each feature name determines which
    combinatorial factor (sigma_j, u_std, etc.) applies.

    Parameters
    ----------
    Xi_tilde : ndarray, shape (n_terms, r)
        Coefficients from normalized-space regression.
    sigma_k : ndarray, shape (r,)
        Singular values from SVD diagonal.
    norm_dict : dict
        Dictionary returned by ``normalize_modal_space``, containing
        ``u_std``, ``T_in_std``, ``T_wall_std`` and other keys.
    feature_names : list of str
        Feature names matching the candidate library column order.

    Returns
    -------
    Xi_sim : ndarray, shape (n_terms, r)
        Coefficients rescaled to physical simulation space.
    """
    Xi_tilde = np.asarray(Xi_tilde, dtype=np.float64)
    sigma_k = np.asarray(sigma_k, dtype=np.float64)

    n_terms, r = Xi_tilde.shape
    if len(feature_names) != n_terms:
        raise ValueError(
            f"feature_names length {len(feature_names)} "
            f"!= n_terms {n_terms}"
        )

    u_scale = float(norm_dict.get("u_iqr", norm_dict.get("u_std", 1.0)))
    T_in_scale = float(norm_dict.get("T_in_iqr", norm_dict.get("T_in_std", 1.0)))
    T_wall_scale = float(norm_dict.get("T_wall_iqr", norm_dict.get("T_wall_std", 1.0)))

    Xi_sim = np.empty_like(Xi_tilde)

    for col, name in enumerate(feature_names):
        factor = _get_rescaling_factors(
            name, sigma_k, u_scale, T_in_scale, T_wall_scale
        )
        Xi_sim[col, :] = Xi_tilde[col, :] * factor

    return Xi_sim


# =============================================================================
# Public API — Sparse regression (STLSQ)
# =============================================================================


def discover_modal_ode(
    dcoeffs_dt: NDArray[np.float64],
    Theta: NDArray[np.float64],
    feature_names: list[str],
    threshold: float = 0.01,
    max_iter: int = 20,
    normalize_columns: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[list[str]]]:
    """Identify sparse ODE system using sequentially thresholded least squares.

    Fits one equation per mode independently, then thresholds and
    refits on active terms until convergence.

    Parameters
    ----------
    dcoeffs_dt : ndarray, shape (nt, r)
        Time derivatives ``da_j/dt`` for each mode.
    Theta : ndarray, shape (nt, n_terms)
        Candidate library matrix from ``build_modal_library``.
    feature_names : list of str
        Feature names matching Theta column order.
    threshold : float
        Coefficient magnitude below which terms are pruned
        (applied in normalized space).
    max_iter : int
        Maximum STLSQ iterations per mode.
    normalize_columns : bool
        If True, normalize Theta columns to unit L2 norm before
        thresholding (essential when modal coefficients span
        orders of magnitude).

    Returns
    -------
    xi : ndarray, shape (n_terms, r)
        Sparse coefficient matrix (normalized space).
    xi_sim : ndarray, shape (n_terms, r)
        Un-normalized coefficients for forward simulation.
        ``dcoeffs_dt ≈ Theta @ xi_sim``.
    selected_terms : list of list of str
        For each mode ``j``, the list of active feature names.
    """
    dcoeffs_dt = np.asarray(dcoeffs_dt, dtype=np.float64)
    Theta = np.asarray(Theta, dtype=np.float64)

    nt, n_terms = Theta.shape
    nt_y, r = dcoeffs_dt.shape
    if nt_y != nt:
        raise ValueError(
            f"Row mismatch: dcoeffs_dt has {nt_y} rows, Theta has {nt}"
        )

    # Column normalization (protects thresholding from magnitude differences)
    if normalize_columns:
        col_norms = np.linalg.norm(Theta, axis=0)
        col_norms[col_norms < 1e-12] = 1.0
        Theta_work = Theta / col_norms[np.newaxis, :]
    else:
        col_norms = np.ones(n_terms, dtype=np.float64)
        Theta_work = Theta.copy()

    xi = np.zeros((n_terms, r), dtype=np.float64)
    xi_sim = np.zeros((n_terms, r), dtype=np.float64)
    selected_terms: list[list[str]] = []

    for j in range(r):
        y = dcoeffs_dt[:, j].copy()
        active = np.ones(n_terms, dtype=bool)

        for _iteration in range(max_iter):
            active_idx = np.flatnonzero(active)
            if active_idx.size == 0:
                break

            # Least squares on active columns (normalized space)
            Theta_active = Theta_work[:, active]
            coefs_active, _res, _rank, _sv = np.linalg.lstsq(
                Theta_active, y, rcond=None
            )

            xi_j = np.zeros(n_terms, dtype=np.float64)
            xi_j[active_idx] = coefs_active

            # Threshold
            small = np.abs(xi_j) < threshold
            small[~active] = False

            if not np.any(small):
                break

            active[small] = False

        # Refit on original (un-normalized) Theta for active columns
        xi_j_sim = np.zeros(n_terms, dtype=np.float64)
        active_idx = np.flatnonzero(active)
        if active_idx.size > 0:
            Theta_active_orig = Theta[:, active]
            coefs_orig, _res, _rank, _sv = np.linalg.lstsq(
                Theta_active_orig, y, rcond=None
            )
            xi_j_sim[active_idx] = coefs_orig

        xi[:, j] = xi_j
        xi_sim[:, j] = xi_j_sim

        terms_j = [
            feature_names[i]
            for i in range(n_terms)
            if abs(xi_j_sim[i]) > 1e-15
        ]
        selected_terms.append(terms_j)

    return xi, xi_sim, selected_terms


# =============================================================================
# Public API — Bootstrap ensemble
# =============================================================================


def bootstrap_sindy(
    dcoeffs_dt: NDArray[np.float64],
    Theta: NDArray[np.float64],
    feature_names: list[str],
    threshold: float = 0.01,
    n_bootstraps: int = 200,
    subsample_frac: float = 0.8,
    normalize_columns: bool = True,
    max_iter: int = 20,
    seed: int = 42,
) -> dict:
    """Bootstrap ensemble of SINDy model fits for uncertainty quantification.

    Runs ``discover_modal_ode`` ``n_bootstraps`` times, each on a random
    subsample (without replacement) of ``subsample_frac * nt`` rows.
    Records which terms are active and their coefficients per bootstrap,
    then computes inclusion probabilities, stability classifications,
    and percentile confidence intervals.

    Parameters
    ----------
    dcoeffs_dt : ndarray, shape (nt, r)
        Time derivatives ``da_j/dt`` for each mode.
    Theta : ndarray, shape (nt, n_terms)
        Candidate library matrix from ``build_modal_library``.
    feature_names : list of str
        Feature names matching Theta column order.
    threshold : float
        STLSQ threshold passed to ``discover_modal_ode``.
    n_bootstraps : int
        Number of bootstrap samples.
    subsample_frac : float
        Fraction of rows to sample without replacement per bootstrap.
    normalize_columns : bool
        Passed to ``discover_modal_ode``.
    max_iter : int
        Passed to ``discover_modal_ode``.
    seed : int
        Seed for ``numpy.random.default_rng``.

    Returns
    -------
    dict with keys:
        xi_mean : ndarray, shape (n_terms, r)
            Mean coefficient across bootstraps.
        xi_std : ndarray, shape (n_terms, r)
            Standard deviation of coefficients.
        xi_ci_lower : ndarray, shape (n_terms, r)
            5th percentile of coefficients.
        xi_ci_upper : ndarray, shape (n_terms, r)
            95th percentile of coefficients.
        inclusion_prob : ndarray, shape (n_terms, r)
            Fraction of bootstraps where each term was selected.
        inclusion_stability : list of list of str, length r
            Per-mode classification: Stable/Frequent/Unstable/Rare.
        selected_terms_stable : list of list of str, length r
            Terms with inclusion_prob > 0.5 for each mode.
    """
    dcoeffs_dt = np.asarray(dcoeffs_dt, dtype=np.float64)
    Theta = np.asarray(Theta, dtype=np.float64)
    nt, n_terms = Theta.shape
    r = dcoeffs_dt.shape[1]

    if dcoeffs_dt.shape[0] != nt:
        raise ValueError(
            f"Row mismatch: dcoeffs_dt has {dcoeffs_dt.shape[0]} rows, "
            f"Theta has {nt}"
        )

    n_subsample = max(2, int(nt * subsample_frac))
    rng = np.random.default_rng(seed)
    idx_all = np.arange(nt)

    # Accumulators
    xi_sum = np.zeros((n_terms, r), dtype=np.float64)
    xi_sum_sq = np.zeros((n_terms, r), dtype=np.float64)
    xi_all = np.zeros((n_bootstraps, n_terms, r), dtype=np.float64)
    selected_count = np.zeros((n_terms, r), dtype=np.int64)

    for b in range(n_bootstraps):
        idx_sub = np.sort(rng.choice(idx_all, size=n_subsample, replace=False))

        _, xi_sim_b, _selected = discover_modal_ode(
            dcoeffs_dt[idx_sub, :],
            Theta[idx_sub, :],
            feature_names,
            threshold=threshold,
            max_iter=max_iter,
            normalize_columns=normalize_columns,
        )

        xi_all[b] = xi_sim_b
        xi_sum += xi_sim_b
        xi_sum_sq += xi_sim_b ** 2

        # Track term selection
        for j in range(r):
            active_mask = np.abs(xi_sim_b[:, j]) > 1e-15
            selected_count[active_mask, j] += 1

        if (b + 1) % 20 == 0 or b == 0:
            print(
                f"    bootstrap {b + 1}/{n_bootstraps}",
                flush=True,
            )

    xi_mean = xi_sum / n_bootstraps
    xi_var = xi_sum_sq / n_bootstraps - xi_mean ** 2
    xi_std = np.sqrt(np.maximum(xi_var, 0.0))

    xi_ci_lower = np.percentile(xi_all, 5.0, axis=0)
    xi_ci_upper = np.percentile(xi_all, 95.0, axis=0)

    inclusion_prob = selected_count / n_bootstraps

    # Stability classification
    inclusion_stability: list[list[str]] = []
    selected_terms_stable: list[list[str]] = []
    for j in range(r):
        mode_stability: list[str] = []
        mode_stable_terms: list[str] = []
        for k in range(n_terms):
            p = inclusion_prob[k, j]
            if p > 0.9:
                label = "Stable"
            elif p > 0.5:
                label = "Frequent"
            elif p > 0.1:
                label = "Unstable"
            else:
                label = "Rare"
            mode_stability.append(label)
            if p > 0.5:
                mode_stable_terms.append(feature_names[k])
        inclusion_stability.append(mode_stability)
        selected_terms_stable.append(mode_stable_terms)

    return {
        "xi_mean": xi_mean,
        "xi_std": xi_std,
        "xi_ci_lower": xi_ci_lower,
        "xi_ci_upper": xi_ci_upper,
        "inclusion_prob": inclusion_prob,
        "inclusion_stability": inclusion_stability,
        "selected_terms_stable": selected_terms_stable,
    }


def _ridge_regression(
    Theta: NDArray[np.float64],
    y: NDArray[np.float64],
    alpha: float = 1e-3,
) -> NDArray[np.float64]:
    """L2-regularized least squares via linear solve.

    Solves (Theta.T @ Theta + alpha * I) @ beta = Theta.T @ y
    using np.linalg.solve.  More stable than lstsq for
    ill-conditioned systems with a small Tikhonov penalty.

    Parameters
    ----------
    Theta : ndarray, shape (M, n_terms)
        Feature matrix.
    y : ndarray, shape (M,) or (M, k)
        Response vector or matrix.
    alpha : float
        Ridge penalty (default 1e-3).

    Returns
    -------
    beta : ndarray, shape (n_terms,) or (n_terms, k)
        Ridge coefficient estimate.
    """
    Theta = np.asarray(Theta, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    n_terms = Theta.shape[1]
    A = Theta.T @ Theta + alpha * np.eye(n_terms, dtype=np.float64)
    b = Theta.T @ y
    return np.linalg.solve(A, b)


def _ridge_refit(
    Theta: NDArray[np.float64],
    y: NDArray[np.float64],
    active: list[int],
    alpha: float,
) -> tuple[NDArray[np.float64], float]:
    """Ridge fit on active column subset. Returns (coef, RSS)."""
    Theta_act = Theta[:, active]
    coef_act = _ridge_regression(Theta_act, y, alpha)
    resid = y - Theta_act @ coef_act
    RSS = float(np.sum(resid ** 2))
    return coef_act, RSS


# =============================================================================
# Public API — Integrated library (weak-form, Phase 1B)
# =============================================================================


def build_integrated_library(
    Theta: NDArray[np.float64],
    dt: float,
    window_size: int,
    r: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct integrated feature library for derivative-free WSINDy.

    Uses cumulative trapezoidal quadrature over sliding windows to
    convert the pointwise ODE into integral form:

        a_k(t_m + Delta_t) - a_k(t_m) = sum_j Xi_{jk}
            * integral_{t_m}^{t_m+Delta_t} Theta_j(tau) dtau

    Parameters
    ----------
    Theta : ndarray, shape (nt, n_terms)
        Candidate library matrix.  The first ``r`` columns must be
        the modal coefficients a_1, a_2, ..., a_r.
    dt : float
        Time step in seconds.  Must be positive.
    window_size : int
        Number of time steps per integration window
        (Delta_t = window_size * dt).
    r : int
        Number of modal coefficients stored in the first columns of
        Theta.

    Returns
    -------
    I_Theta : ndarray, shape (M, n_terms)
        Integrated feature matrix.  Row ``m`` is the cumulative
        integral of Theta from t_m to t_{m + window_size}.
    Delta_a : ndarray, shape (M, r)
        Response vector.  Row ``m`` is
        a_k(t_{m + window_size}) - a_k(t_m) for each mode k.
    """
    try:
        from scipy.integrate import cumulative_trapezoid

        def _cumtrapz_col(col: NDArray[np.float64]) -> NDArray[np.float64]:
            return cumulative_trapezoid(col, dx=dt, initial=0)

    except ImportError:
        from scipy.integrate import cumtrapz

        def _cumtrapz_col(col: NDArray[np.float64]) -> NDArray[np.float64]:
            result = cumtrapz(col, dx=dt)
            return np.insert(result, 0, 0.0)

    Theta = np.asarray(Theta, dtype=np.float64)

    nt, n_terms = Theta.shape
    if nt < window_size + 1:
        raise ValueError(
            f"Theta has {nt} rows, must have at least "
            f"{window_size + 1} for window_size={window_size}"
        )
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    M = nt - window_size

    # Cumulative trapezoidal integral for each column
    Theta_cum = np.empty_like(Theta)
    for j in range(n_terms):
        Theta_cum[:, j] = _cumtrapz_col(Theta[:, j])

    I_Theta = np.empty((M, n_terms), dtype=np.float64)
    for m in range(M):
        I_Theta[m, :] = Theta_cum[m + window_size, :] - Theta_cum[m, :]

    # Replace integrated constant column with Delta_t
    for j in range(n_terms):
        if np.allclose(Theta[:, j], 1.0):
            I_Theta[:, j] = window_size * dt

    Delta_a = (
        Theta[window_size:, :r].astype(np.float64)
        - Theta[:-window_size, :r].astype(np.float64)
    )

    return I_Theta, Delta_a


# =============================================================================
# Public API — Unified E-SINDy / BIC pipeline (Phase 1B)
# =============================================================================


def discover_modal_ode_pipeline(
    Theta_int: NDArray[np.float64],
    Delta_a: NDArray[np.float64],
    feature_names: list[str],
    B: int = 100,
    P_crit: float = 0.80,
    threshold: float = 0.01,
    alpha: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Unified sequential identification: E-SINDy → BIC stepwise → ridge refit.

    Step 1: E-SINDy bootstrap consensus — sub-sample without
        replacement, fit ridge on full library, apply STLSQ threshold
        to zero out small coefficients, compute inclusion
        probabilities, build hard support mask at threshold P_crit.
    Step 2: BIC forward stepwise selection per mode — start from
        consensus support, greedily add terms that improve BIC
        by >= 10, cap at 5 terms per mode.  Each trial fit uses
        ridge regression.
    Step 3: Ridge refit on final support using full data.

    Parameters
    ----------
    Theta_int : ndarray, shape (M, n_terms)
        Feature matrix (integrated or derivative form).
    Delta_a : ndarray, shape (M, r)
        Response vector (integrated increments or derivatives).
    feature_names : list of str
        Feature names matching Theta_int column order.
    B : int
        Number of bootstrap iterations.
    P_crit : float
        Inclusion probability threshold for hard support (0.0–1.0).
    threshold : float
        STLSQ coefficient threshold applied after ridge regression
        inside each bootstrap replicate (default 0.01).  Terms with
        |coeff| < threshold are zeroed out before counting inclusion.
    alpha : float
        Ridge (L2) regularization penalty (default 1e-3).
    seed : int
        Random seed for bootstrap sampling.

    Returns
    -------
    dict with keys:
        xi_sim : ndarray, shape (n_terms, r)
            Final coefficient matrix (OLS refit on consensus support).
        active_mask : ndarray, shape (n_terms, r)
            Binary mask of selected terms (bool).
        inclusion_prob : ndarray, shape (n_terms, r)
            Fraction of bootstraps where each term was active.
        selected_terms : list of list of str
            Per mode, the active term names.
        n_terms_per_mode : list of int
            Number of active terms selected per mode.
        bic_values : list of list of float
            Per mode, BIC trajectory during stepwise selection.
        converged : list of bool
            Per mode, whether BIC stepwise converged.
    """
    Theta_int = np.asarray(Theta_int, dtype=np.float64)
    Delta_a = np.asarray(Delta_a, dtype=np.float64)

    M, n_terms = Theta_int.shape
    r = Delta_a.shape[1]
    if Delta_a.shape[0] != M:
        raise ValueError(
            f"Row mismatch: Delta_a has {Delta_a.shape[0]} rows, "
            f"Theta_int has {M}"
        )

    rng = np.random.default_rng(seed)
    idx_all = np.arange(M, dtype=np.int64)
    n_subsample = max(2, int(0.75 * M))

    # ------------------------------------------------------------------
    # Step 1 — E-SINDy bootstrap consensus
    # ------------------------------------------------------------------
    selected_count = np.zeros((n_terms, r), dtype=np.int64)

    for b in range(B):
        idx_sub = np.sort(
            rng.choice(idx_all, size=n_subsample, replace=False)
        )
        Theta_b = Theta_int[idx_sub, :]
        Delta_b = Delta_a[idx_sub, :]

        try:
            Xi_b = _ridge_regression(Theta_b, Delta_b, alpha)
        except np.linalg.LinAlgError:
            Xi_b = np.linalg.pinv(Theta_b) @ Delta_b

        for k in range(r):
            active = np.abs(Xi_b[:, k]) >= threshold
            selected_count[active, k] += 1

        if (b + 1) % 20 == 0:
            print(f"  E-SINDy bootstrap {b + 1}/{B}", flush=True)

    inclusion_prob = selected_count.astype(np.float64) / B

    # Hard support mask
    active_mask = inclusion_prob >= P_crit

    # ------------------------------------------------------------------
    # Step 2 — BIC forward stepwise selection per mode
    # ------------------------------------------------------------------
    xi_sim = np.zeros((n_terms, r), dtype=np.float64)
    selected_terms: list[list[str]] = []
    n_terms_per_mode: list[int] = []
    bic_values: list[list[float]] = []
    converged: list[bool] = []
    max_terms = 5

    constant_idx = None
    try:
        constant_idx = feature_names.index("1")
    except ValueError:
        pass

    for k in range(r):
        y = Delta_a[:, k].copy()

        # Intercept-only BIC (residuals around mean)
        RSS0 = np.sum((y - np.mean(y)) ** 2)
        if RSS0 < 1e-30:
            bic_current = float(M * np.log(np.finfo(np.float64).eps))
        else:
            bic_current = float(M * np.log(RSS0 / M))

        bic_traj = [bic_current]

        # Candidate pool from consensus
        candidates = [
            j for j in range(n_terms)
            if active_mask[j, k]
        ]

        if not candidates:
            selected_terms.append([])
            n_terms_per_mode.append(0)
            bic_values.append(bic_traj)
            converged.append(False)
            continue

        active_set: list[int] = []
        mode_converged = False

        while len(active_set) < max_terms:
            best_bic = np.inf
            best_j = -1

            for j in candidates:
                if j in active_set:
                    continue
                trial = active_set + [j]

                if len(trial) == 0:
                    continue

                try:
                    coef_act, RSS = _ridge_refit(
                        Theta_int, y, trial, alpha,
                    )
                except np.linalg.LinAlgError:
                    coef = np.linalg.pinv(Theta_int[:, trial]) @ y
                    resid = y - Theta_int[:, trial] @ coef
                    RSS = float(np.sum(resid ** 2))

                if RSS < 1e-30:
                    BIC_j = float(
                        M * np.log(np.finfo(np.float64).eps)
                        + len(trial) * np.log(M)
                    )
                else:
                    BIC_j = float(
                        M * np.log(RSS / M) + len(trial) * np.log(M)
                    )

                if BIC_j < best_bic:
                    best_bic = BIC_j
                    best_j = j

            if best_j < 0:
                break

            if bic_current - best_bic < 10.0:
                mode_converged = True
                break

            active_set.append(best_j)
            bic_current = best_bic
            bic_traj.append(bic_current)

        if not mode_converged and len(active_set) == max_terms:
            mode_converged = True

        bic_values.append(bic_traj)
        converged.append(mode_converged)

        # ------------------------------------------------------------------
        # Step 3 — Ridge refit on full data
        # ------------------------------------------------------------------
        if active_set:
            try:
                coef_full = _ridge_regression(
                    Theta_int[:, active_set], y, alpha,
                )
            except np.linalg.LinAlgError:
                coef_full = (
                    np.linalg.pinv(Theta_int[:, active_set]) @ y
                )

            for idx_local, j_term in enumerate(active_set):
                xi_sim[j_term, k] = coef_full[idx_local]

            terms_k = [feature_names[j] for j in active_set]
        else:
            terms_k = []

        selected_terms.append(terms_k)
        n_terms_per_mode.append(len(active_set))

        # Update active_mask to reflect BIC selection
        active_mask[:, k] = False
        for j_term in active_set:
            active_mask[j_term, k] = True

    return {
        "xi_sim": xi_sim,
        "active_mask": active_mask,
        "inclusion_prob": inclusion_prob,
        "selected_terms": selected_terms,
        "n_terms_per_mode": n_terms_per_mode,
        "bic_values": bic_values,
        "converged": converged,
    }


# =============================================================================
# Public API — Trajectory refinement & dissipativity (Phase 2)
# =============================================================================


def refine_trajectory_ode(
    active_mask: NDArray[np.bool_],
    xi_init: NDArray[np.float64],
    feature_names: list[str],
    coeffs: NDArray[np.float64],
    t: NDArray[np.float64],
    u: NDArray[np.float64],
    T_in: NDArray[np.float64],
    T_wall: NDArray[np.float64],
    T_horizon: int = 100,
    n_windows: Optional[int] = 50,
    max_iter: int = 50,
    gtol: float = 1e-6,
    alpha: float = 1e-3,
    seed: int = 42,
) -> tuple[NDArray[np.float64], dict]:
    """Two-stage trajectory fine-tuning of SINDy-identified ODE coefficients.

    Optimizes each mode's active coefficients by minimizing trajectory
    integration error over sliding windows using L-BFGS-B with
    dissipativity constraints on diagonal self-coupling terms.

    Parameters
    ----------
    active_mask : ndarray, shape (n_terms, r)
        Boolean mask where True indicates active term (from E-SINDy
        consensus).
    xi_init : ndarray, shape (n_terms, r)
        Initial coefficient estimate (from ridge refit in pipeline).
    feature_names : list of str
        Feature names matching library columns.
    coeffs : ndarray, shape (nt, r)
        Training modal coefficients a_k(t) — ground truth trajectory.
    t : ndarray, shape (nt,)
        Time stamps [s].
    u : ndarray, shape (nt,)
        Mass flow rate.
    T_in : ndarray, shape (nt,)
        Inlet temperature.
    T_wall : ndarray, shape (nt,)
        Surface wall temperature.
    T_horizon : int
        Sliding window trajectory length in time steps (100–200).
    n_windows : int or None
        Number of randomly sampled windows for trajectory fitting
        (default 50).  If None, uses all possible windows with stride
        T_horizon // 2.  Random sampling dramatically reduces
        solve_ivp calls while maintaining optimization quality.
    max_iter : int
        Maximum L-BFGS-B iterations.
    gtol : float
        Gradient tolerance for convergence.
    alpha : float
        Ridge penalty (reserved for future use; not used internally
        since L-BFGS-B optimization is unregularized).
    seed : int
        Random seed for window subsampling (per-mode seed = seed + k).

    Returns
    -------
    xi_refined : ndarray, shape (n_terms, r)
        Optimized coefficient matrix.
    opt_info : dict
        Keys: success, nfev, final_loss, initial_loss, trajectory_rmse
        (each is a list of length r).
    """
    from scipy.integrate import solve_ivp
    from scipy.optimize import minimize

    active_mask = np.asarray(active_mask, dtype=bool)
    xi_init = np.asarray(xi_init, dtype=np.float64)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    T_in = np.asarray(T_in, dtype=np.float64)
    T_wall = np.asarray(T_wall, dtype=np.float64)

    n_terms, r = xi_init.shape
    nt = coeffs.shape[0]

    if T_horizon >= nt:
        raise ValueError(
            f"T_horizon ({T_horizon}) must be < nt ({nt})"
        )

    xi_refined = xi_init.copy()
    success_list: list[bool] = []
    nfev_list: list[int] = []
    final_loss_list: list[float] = []
    initial_loss_list: list[float] = []
    trajectory_rmse_list: list[float] = []

    for k in range(r):
        active_idx = np.flatnonzero(active_mask[:, k])

        if active_idx.size == 0:
            success_list.append(False)
            nfev_list.append(0)
            final_loss_list.append(0.0)
            initial_loss_list.append(0.0)
            trajectory_rmse_list.append(0.0)
            continue

        theta_0 = xi_init[active_idx, k].copy()

        diagonal_name = f"a_{k + 1}*a_{k + 1}"
        bounds = []
        for idx in active_idx:
            name = feature_names[idx]
            if name == diagonal_name:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))

        # Window selection
        n_possible = nt - T_horizon
        if n_windows is not None:
            if n_possible <= n_windows:
                window_starts = list(range(n_possible))
            else:
                rng_win = np.random.default_rng(seed + k)
                window_starts = sorted(
                    int(x) for x in
                    rng_win.choice(n_possible, size=n_windows, replace=False)
                )
            n_win_label = len(window_starts)
        else:
            window_starts = list(
                range(0, nt - T_horizon, max(1, T_horizon // 2))
            )
            n_win_label = len(window_starts)

        print(
            f"  Refining mode {k + 1}/{r}: "
            f"window-based trajectory fitting with {n_win_label} windows",
            flush=True,
        )

        def objective(theta_active: NDArray[np.float64]) -> float:
            xi_full = xi_init.copy()
            xi_full[active_idx, k] = theta_active

            total_mse = 0.0
            n_windows = 0

            for m in window_starts:
                t_span = (float(t[m]), float(t[m + T_horizon]))
                a0 = coeffs[m, :].copy()
                t_eval = t[m:m + T_horizon + 1].copy()

                def _rhs_opt(t_val: float, a_state: NDArray[np.float64]) -> NDArray[np.float64]:
                    u_val = float(np.interp(t_val, t, u))
                    Tin_val = float(np.interp(t_val, t, T_in))
                    T_wall_val = float(np.interp(t_val, t, T_wall))
                    theta_row = _build_modal_theta_loc(
                        a_state, u_val, Tin_val, feature_names, T_wall_val,
                    )
                    return theta_row @ xi_full

                try:
                    sol = solve_ivp(
                        _rhs_opt, t_span, a0,
                        method="RK45", rtol=1e-6, atol=1e-8,
                        t_eval=t_eval,
                    )
                    if sol.success and np.all(np.isfinite(sol.y)):
                        a_pred = sol.y[k, :]
                        a_true = coeffs[m:m + T_horizon + 1, k]
                        sq_err = (a_pred - a_true) ** 2
                        total_mse += float(np.mean(sq_err))
                        n_windows += 1
                except Exception:
                    pass

            if n_windows == 0:
                return 1e10

            return total_mse / n_windows

        loss_0 = objective(theta_0)
        initial_loss_list.append(loss_0)

        result = minimize(
            objective,
            theta_0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max_iter, "gtol": gtol},
        )

        xi_refined[active_idx, k] = result.x
        success_list.append(result.success)
        nfev_list.append(int(result.nfev))
        final_loss_list.append(float(result.fun))

        # Compute final trajectory RMSE
        t_span_full = (float(t[0]), float(t[-1]))
        a0_full = coeffs[0, :].copy()
        xi_full_final = xi_refined.copy()

        def _rhs_full(t_val: float, a_state: NDArray[np.float64]) -> NDArray[np.float64]:
            u_val = float(np.interp(t_val, t, u))
            Tin_val = float(np.interp(t_val, t, T_in))
            T_wall_val = float(np.interp(t_val, t, T_wall))
            theta_row = _build_modal_theta_loc(
                a_state, u_val, Tin_val, feature_names, T_wall_val,
            )
            return theta_row @ xi_full_final

        try:
            sol_full = solve_ivp(
                _rhs_full, t_span_full, a0_full,
                method="RK45", rtol=1e-6, atol=1e-8,
                t_eval=t,
            )
            if sol_full.success and np.all(np.isfinite(sol_full.y)):
                a_pred_full = sol_full.y[k, :]
                a_true_full = coeffs[:, k]
                rmse_val = float(
                    np.sqrt(np.mean((a_pred_full - a_true_full) ** 2))
                )
            else:
                rmse_val = np.inf
        except Exception:
            rmse_val = np.inf

        trajectory_rmse_list.append(rmse_val)

    opt_info = {
        "success": success_list,
        "nfev": nfev_list,
        "final_loss": final_loss_list,
        "initial_loss": initial_loss_list,
        "trajectory_rmse": trajectory_rmse_list,
    }

    return xi_refined, opt_info


def verify_ode_stability(
    xi_sim: NDArray[np.float64],
    feature_names: list[str],
    initial_state: NDArray[np.float64],
    u_seq: NDArray[np.float64],
    T_in_seq: NDArray[np.float64],
    T_wall_seq: NDArray[np.float64],
    dt: float,
    T_max_steps: int = 5000,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> dict:
    """Verify long-term numerical stability of the identified ODE system.

    Forward-integrates the ODE over ``T_max_steps`` and detects
    divergence (NaN / Inf in solution).

    Parameters
    ----------
    xi_sim : ndarray, shape (n_terms, r)
        Coefficient matrix.
    feature_names : list of str
        Feature names matching library columns.
    initial_state : ndarray, shape (r,)
        Initial modal coefficients a(t=0).
    u_seq : ndarray, shape (nt_input,)
        Mass flow sequence for the integration period.
    T_in_seq : ndarray, shape (nt_input,)
        Inlet temperature sequence.
    T_wall_seq : ndarray, shape (nt_input,)
        Wall temperature sequence.
    dt : float
        Time step of input sequences.
    T_max_steps : int
        Maximum number of integration steps (default 5000).
    rtol : float
        Relative tolerance for the integrator.
    atol : float
        Absolute tolerance for the integrator.

    Returns
    -------
    dict with keys:
        stable : bool
            True if integration completed without NaN/Inf.
        diverged : bool
            True if NaN/Inf detected.
        n_steps_completed : int
            Number of steps integrated before failure (or total).
        final_state : ndarray, shape (r,)
            Final state vector.
        max_excursion : float
            Max absolute value of any modal coefficient.
        trajectory : ndarray, shape (n_out, r)
            Full trajectory (may be truncated if diverged).
        t_out : ndarray, shape (n_out,)
            Time points.
    """
    from scipy.integrate import solve_ivp

    xi_sim = np.asarray(xi_sim, dtype=np.float64)
    initial_state = np.asarray(initial_state, dtype=np.float64)
    u_seq = np.asarray(u_seq, dtype=np.float64)
    T_in_seq = np.asarray(T_in_seq, dtype=np.float64)
    T_wall_seq = np.asarray(T_wall_seq, dtype=np.float64)

    r = initial_state.shape[0]
    n_input = len(u_seq)

    n_repeats = max(1, (T_max_steps + n_input) // n_input)
    u_long = np.tile(u_seq, n_repeats)[:T_max_steps + 1]
    T_in_long = np.tile(T_in_seq, n_repeats)[:T_max_steps + 1]
    T_wall_long = np.tile(T_wall_seq, n_repeats)[:T_max_steps + 1]
    t_long = np.arange(len(u_long), dtype=np.float64) * dt

    t_span = (0.0, float(T_max_steps * dt))
    t_eval = np.arange(0.0, float(T_max_steps * dt) + 1e-12, dt)

    def _rhs_stab(t_val: float, a_state: NDArray[np.float64]) -> NDArray[np.float64]:
        u_val = float(np.interp(t_val, t_long, u_long))
        Tin_val = float(np.interp(t_val, t_long, T_in_long))
        T_wall_val = float(np.interp(t_val, t_long, T_wall_long))
        theta_row = _build_modal_theta_loc(
            a_state, u_val, Tin_val, feature_names, T_wall_val,
        )
        return theta_row @ xi_sim

    try:
        sol = solve_ivp(
            _rhs_stab, t_span, initial_state.copy(),
            method="RK45", rtol=rtol, atol=atol,
            t_eval=t_eval,
        )
    except Exception:
        sol = None

    if sol is None or not sol.success:
        try:
            sol = solve_ivp(
                _rhs_stab, t_span, initial_state.copy(),
                method="BDF", rtol=rtol, atol=atol,
                t_eval=t_eval,
            )
        except Exception:
            sol = None

    if sol is None:
        return {
            "stable": False,
            "diverged": True,
            "n_steps_completed": 0,
            "final_state": initial_state,
            "max_excursion": float(np.max(np.abs(initial_state))),
            "trajectory": initial_state[np.newaxis, :],
            "t_out": np.array([0.0]),
        }

    trajectory = np.asarray(sol.y.T, dtype=np.float64)
    t_out = np.asarray(sol.t, dtype=np.float64)

    finite_mask = np.all(np.isfinite(trajectory), axis=1)
    has_nan_inf = not np.all(finite_mask)

    # Divergence: NaN/Inf detected OR integrator terminated before t_end
    # (indicating blowup that prevented completion of the full interval)
    reached_end = abs(t_out[-1] - t_span[1]) / max(t_span[1], 1e-12) < 1e-6
    diverged = has_nan_inf or (not sol.success) or (not reached_end)

    if diverged:
        n_steps = int(np.sum(finite_mask))
    else:
        n_steps = len(t_out)

    if n_steps > 0:
        final_state = trajectory[n_steps - 1, :]
        max_excursion = float(np.max(np.abs(trajectory[:n_steps, :])))
        traj_out = trajectory[:n_steps, :]
        t_final = t_out[:n_steps]
    else:
        final_state = initial_state
        max_excursion = float(np.max(np.abs(initial_state)))
        traj_out = trajectory
        t_final = t_out

    return {
        "stable": not diverged,
        "diverged": diverged,
        "n_steps_completed": n_steps,
        "final_state": final_state,
        "max_excursion": max_excursion,
        "trajectory": traj_out,
        "t_out": t_final,
    }


# =============================================================================
# Public API — Forward integration
# =============================================================================


def simulate_modal_ode(
    xi_sim: NDArray[np.float64],
    feature_names: list[str],
    t_span: tuple[float, float],
    a0: NDArray[np.float64],
    u_func: Callable[[float], float],
    T_in_func: Callable[[float], float],
    t_eval: Optional[NDArray[np.float64]] = None,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> NDArray[np.float64]:
    """Forward-integrate the identified modal ODE system.

    Solves

        da_j/dt = sum_k xi_sim[k, j] * theta_k(a, u(t), T_in(t))

    using ``scipy.integrate.solve_ivp``.  The right-hand side is
    assembled at each solver step by reconstructing the candidate
    feature vector from the current modal state and input values.

    Parameters
    ----------
    xi_sim : ndarray, shape (n_terms, r)
        Un-normalized coefficient matrix (from ``discover_modal_ode``).
    feature_names : list of str
        Feature names matching the library columns used to produce
        ``xi_sim``.
    t_span : tuple of float
        Integration interval ``(t_start, t_end)``.
    a0 : ndarray, shape (r,)
        Initial modal coefficients ``a_j(t_start)``.
    u_func : callable
        ``u(t) -> float`` returning mass flow at time ``t``.
    T_in_func : callable
        ``T_in(t) -> float`` returning inlet temperature at time ``t``.
    t_eval : ndarray or None
        Times at which to store the solution.  If None, the solver's
        internal steps are used.
    method : str
        Integration method passed to ``solve_ivp``.  Default ``"RK45"``.
        Will retry with ``"BDF"`` if the integrator fails or returns NaN.
    rtol : float
        Relative tolerance.
    atol : float
        Absolute tolerance.

    Returns
    -------
    a_pred : ndarray, shape (nt_out, r)
        Predicted modal coefficients at each output time step.
    """
    from scipy.integrate import solve_ivp

    xi_sim = np.asarray(xi_sim, dtype=np.float64)
    a0 = np.asarray(a0, dtype=np.float64)

    n_terms, r = xi_sim.shape
    if len(a0) != r:
        raise ValueError(
            f"a0 length {len(a0)} does not match xi_sim mode count {r}"
        )

    t_start, t_end = t_span

    def _rhs(t: float, a: NDArray[np.float64]) -> NDArray[np.float64]:
        u_val = float(u_func(t))
        Tin_val = float(T_in_func(t))
        theta_row = _build_modal_theta_loc(
            a, u_val, Tin_val, feature_names
        )
        return theta_row @ xi_sim  # (n_terms,) @ (n_terms, r) -> (r,)

    # Primary integration attempt
    sol = solve_ivp(
        fun=_rhs,
        t_span=(float(t_start), float(t_end)),
        y0=a0,
        t_eval=t_eval if t_eval is not None else None,
        method=method,
        rtol=rtol,
        atol=atol,
    )

    a_pred = sol.y.T  # (nt_out, r)

    # Fallback: retry with BDF if solution failed or produced NaN
    if (not sol.success) or np.any(~np.isfinite(a_pred)):
        print(
            f"simulate_modal_ode: {method} failed (success={sol.success}, "
            f"NaN={bool(np.any(~np.isfinite(a_pred)))}). Retrying with BDF.",
            flush=True,
        )
        sol = solve_ivp(
            fun=_rhs,
            t_span=(float(t_start), float(t_end)),
            y0=a0,
            t_eval=t_eval if t_eval is not None else None,
            method="BDF",
            rtol=rtol,
            atol=atol,
        )
        a_pred = sol.y.T

    if not sol.success:
        raise RuntimeError(f"solve_ivp failed after fallback: {sol.message}")

    return a_pred


# =============================================================================
# Private helpers
# =============================================================================


def _build_modal_theta_loc(
    a: NDArray[np.float64],
    u_val: float,
    T_in_val: float,
    feature_names: list[str],
    T_wall_val: float = 0.0,
) -> NDArray[np.float64]:
    """Build a single Theta row from the current modal state and inputs.

    Parameters
    ----------
    a : ndarray, shape (r,)
        Current modal coefficient values.
    u_val : float
        Current mass flow.
    T_in_val : float
        Current inlet temperature.
    feature_names : list of str
        Ordered feature names corresponding to library columns.
    T_wall_val : float
        Current wall temperature (default 0.0 for legacy compatibility).

    Returns
    -------
    theta_row : ndarray, shape (n_terms,)
        Candidate feature vector at the current state.
    """
    n_terms = len(feature_names)
    values = np.empty(n_terms, dtype=np.float64)

    for idx, name in enumerate(feature_names):
        values[idx] = _eval_feature(name, a, u_val, T_in_val, T_wall_val)

    return values


_FACTOR_RE_A = re.compile(r"^a_(\d+)$")
_FACTOR_RE_AP = re.compile(r"^a_(\d+)\^(\d+)$")
_FACTOR_RE_U = re.compile(r"^u$")
_FACTOR_RE_UP = re.compile(r"^u\^(\d+)$")
_FACTOR_RE_TIN = re.compile(r"^T_in$")
_FACTOR_RE_TINP = re.compile(r"^T_in\^(\d+)$")
_FACTOR_RE_TWALL = re.compile(r"^T_wall$")
_FACTOR_RE_TWALLP = re.compile(r"^T_wall\^(\d+)$")
_FACTOR_RE_1 = re.compile(r"^1$")


def _eval_feature(
    name: str,
    a: NDArray[np.float64],
    u_val: float,
    T_in_val: float,
    T_wall_val: float = 0.0,
) -> float:
    """Evaluate a single candidate feature from its string name.

    Handles all feature name formats generated by
    ``build_modal_library``, including compound terms joined by ``*``.
    """
    # Fast path for atomic names (most common case for simple libraries)
    if "*" not in name:
        return _eval_atomic_factor(name, a, u_val, T_in_val, T_wall_val)

    factors = name.split("*")
    result = 1.0
    for factor in factors:
        result *= _eval_atomic_factor(factor, a, u_val, T_in_val, T_wall_val)
    return result


def _eval_atomic_factor(
    factor: str,
    a: NDArray[np.float64],
    u_val: float,
    T_in_val: float,
    T_wall_val: float = 0.0,
) -> float:
    """Evaluate a single factor (atom) of a feature name.

    An atomic factor is one of: ``1``, ``u``, ``u^k``, ``T_in``,
    ``T_in^k``, ``T_wall``, ``T_wall^k``, ``a_j``, ``a_j^k``.
    """
    # a_j^k  (k >= 2)
    m = _FACTOR_RE_AP.match(factor)
    if m is not None:
        j = int(m.group(1)) - 1
        k = int(m.group(2))
        return float(a[j] ** k)

    # a_j
    m = _FACTOR_RE_A.match(factor)
    if m is not None:
        j = int(m.group(1)) - 1
        return float(a[j])

    # u^k
    m = _FACTOR_RE_UP.match(factor)
    if m is not None:
        k = int(m.group(1))
        return float(u_val ** k)

    # u
    if _FACTOR_RE_U.match(factor):
        return float(u_val)

    # T_in^k
    m = _FACTOR_RE_TINP.match(factor)
    if m is not None:
        k = int(m.group(1))
        return float(T_in_val ** k)

    # T_in
    if _FACTOR_RE_TIN.match(factor):
        return float(T_in_val)

    # T_wall^k
    m = _FACTOR_RE_TWALLP.match(factor)
    if m is not None:
        k = int(m.group(1))
        return float(T_wall_val ** k)

    # T_wall
    if _FACTOR_RE_TWALL.match(factor):
        return float(T_wall_val)

    # 1
    if _FACTOR_RE_1.match(factor):
        return 1.0

    raise ValueError(f"Unrecognized feature factor: {factor!r}")

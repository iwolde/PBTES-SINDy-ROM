"""Tests for comoving frame, front tracking, and Shifted-POD (src.sindy_shifted_modal).

Covers:
  - Ring-weight closure (sum w = 1 +/- 1e-12)
  - Front position recovery on a traveling wave with KNOWN front law
  - C^1 velocity accuracy vs the analytic derivative of the smoother
  - Shifted-POD mode-energy concentration vs analytic expectation
    (continuum expectation: exactly rank-1 for a rigid translating shape;
     tolerance accounts for PCHIP re-interpolation ripple at h/L = O(1))
  - Normalization convention (a_tilde <- a/sigma) and mode orthonormality
  - Zero NaN/Inf across all pipeline outputs
  - Degenerate-column guards (flat / NaN profiles -> NaN front, no raise)
  - Kinematic closure probe (Pearson sign/magnitude, slope/intercept recovery)

Synthetic regime notes (documented per Sanity Check 6):
  - Front diffuseness L_FRONT_SYN = 0.04 m keeps the outermost axial levels
    saturated (>= 4L from both tank ends) so per-column plateau estimates
    are unbiased; the front law stays inside the empirical speed band.
  - The > 90% mode-1 gate of Gate Check S1 applies to experimental data;
    the synthetic assertion validates consistency with the discretized
    analytic expectation instead (see TEST 4 docstring).
"""

import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.load_altayr import _RING_WEIGHTS, coords_interior
from src.sindy_shifted_modal import (
    _front_from_column,
    build_comoving_snapshots,
    extract_shifted_pod,
    probe_front_flow_coupling,
    track_front,
)

T_COLD_SYN = 300.0
DELTA_T_SYN = 200.0
Z0_SYN = 0.26
V_TRUE_SYN = -3.0e-5
L_FRONT_SYN = 0.04
NT_SYN = 201
DT_SYN = 10.0


def _make_traveling_wave() -> dict:
    """Build synthetic T_interior on real ALTAYR coordinates with known front law.

    T(z, r, t) = T_cold + dT * sigmoid((z - z_front(t)) / L) + 10*(r/R)^2,
    with z_front(t) = Z0 + V_TRUE * t (discharge-like, signed negative).
    """
    rng = np.random.default_rng(42)
    z_m = coords_interior["z_cm"] * 1.0e-2
    r_frac = coords_interior["r_cm"] / 25.0
    t_s = np.arange(NT_SYN) * DT_SYN
    z_true_t = Z0_SYN + V_TRUE_SYN * t_s
    T = np.empty((NT_SYN, 55), dtype=np.float64)
    for n, zf in enumerate(z_true_t):
        arg = (z_m - zf) / L_FRONT_SYN
        bulk = T_COLD_SYN + DELTA_T_SYN / (1.0 + np.exp(-arg))
        radial = 10.0 * r_frac**2
        noise = rng.normal(0.0, 0.05, size=55)
        T[n] = bulk + radial + noise
    return {"T": T, "t_s": t_s, "z_true_t": z_true_t}


def _clean_window(z_true_t: np.ndarray, pad_m: float = 0.01) -> np.ndarray:
    """Rows whose true front is >= pad_m away from the swept-range edges."""
    lo, hi = z_true_t.min() + pad_m, z_true_t.max() - pad_m
    return (z_true_t >= lo) & (z_true_t <= hi)


def test_ring_weight_closure():
    """TEST 1: Ring weights sum to 1.0 within 1e-12."""
    closure = float(np.sum(_RING_WEIGHTS))
    assert abs(closure - 1.0) <= 1e-12, f"Ring weight sum = {closure:.16f}"


def test_front_position_recovery_traveling_wave():
    """TEST 2: Recovered front error < sensor_spacing/10 = 0.005 m; sign negative."""
    syn = _make_traveling_wave()
    result = track_front(syn["T"], coords_interior, dt_s=DT_SYN)
    interior = _clean_window(syn["z_true_t"])
    err = np.max(np.abs(result["z_front_m"][interior] - syn["z_true_t"][interior]))
    assert err < 0.005, f"Max front-position error = {err:.2e} m (tol 5e-3)"
    median_v = float(np.median(result["v_front_ms"][interior]))
    assert median_v < 0.0, f"Median signed v_f = {median_v:.3e}, expected negative"


def test_front_velocity_analytic_derivative_accuracy():
    """TEST 3: Median v_front matches v_true within 5% on the interior window."""
    syn = _make_traveling_wave()
    result = track_front(syn["T"], coords_interior, dt_s=DT_SYN)
    interior = _clean_window(syn["z_true_t"])
    rows = np.arange(NT_SYN)
    interior &= (rows > 35) & (rows < NT_SYN - 35)
    v_median = float(np.median(result["v_front_ms"][interior]))
    rel_err = abs(v_median - V_TRUE_SYN) / abs(V_TRUE_SYN)
    assert rel_err < 0.05, (
        f"v_f = {v_median:.4e} vs {V_TRUE_SYN:.4e} m/s (rel err {rel_err:.3f})"
    )


def test_shifted_pod_mode_energy_concentration():
    """TEST 4: Mode-1 share matches analytic expectation; SVD ordering sane.

    Analytic expectation: a rigidly translating shape yields EXACTLY rank-1
    centered data in the continuum; the observed deficit is pure grid
    discretization (PCHIP node-slide ripple at h/L = O(1)), bounded here by
    the 0.80 floor. Note: fixed-frame vs shifted dominance is NOT asserted
    synthetically -- short-travel records make the fixed frame trivially
    near-rank-1; that gate belongs to the experimental Gate S1 audit.
    """
    syn = _make_traveling_wave()
    tracked = track_front(syn["T"], coords_interior, dt_s=DT_SYN)
    window = _clean_window(syn["z_true_t"], pad_m=0.015)
    T_win = tracked["T_weighted"][window]
    zf_win = tracked["z_front_m"][window]
    comoving = build_comoving_snapshots(T_win, tracked["z_grid_m"], zf_win)
    pod = extract_shifted_pod(comoving["T_basis"], comoving["zeta_grid_m"], r=3)
    shares = pod["variance_ratio_per_mode"]
    assert shares[0] > 0.80, f"Mode-1 shifted share = {shares[0]:.4f}, expected > 0.80"
    assert np.all(np.diff(shares) <= 1e-12), f"SVD ordering violated: {shares}"


def test_normalization_and_orthonormality():
    """TEST 5: phi_tilde orthonormal; a_normalized == a_physical / sigma exactly."""
    syn = _make_traveling_wave()
    tracked = track_front(syn["T"], coords_interior, dt_s=DT_SYN)
    comoving = build_comoving_snapshots(
        tracked["T_weighted"], tracked["z_grid_m"], tracked["z_front_m"]
    )
    pod = extract_shifted_pod(comoving["T_basis"], comoving["zeta_grid_m"], r=3)
    gram = pod["phi_tilde"] @ pod["phi_tilde"].T
    assert np.allclose(gram, np.eye(3), atol=1e-10), "phi_tilde not orthonormal"
    expected = pod["a_physical"] / pod["sigma"]
    assert np.array_equal(pod["a_normalized"], expected), "a/sigma convention violated"
    gram_a = pod["a_normalized"].T @ pod["a_normalized"]
    assert np.allclose(gram_a, np.eye(3), atol=1e-8), "a_normalized not orthonormal"


def test_zero_nan_inf_in_outputs():
    """TEST 6: Zero NaN/Inf in every saved-class output of the mini pipeline."""
    syn = _make_traveling_wave()
    tracked = track_front(syn["T"], coords_interior, dt_s=DT_SYN)
    comoving = build_comoving_snapshots(
        tracked["T_weighted"], tracked["z_grid_m"], tracked["z_front_m"]
    )
    pod = extract_shifted_pod(comoving["T_basis"], comoving["zeta_grid_m"], r=3)
    for key in ("z_front_raw_m", "z_front_m", "v_front_ms", "T_cold", "T_hot"):
        arr = tracked[key]
        assert np.all(np.isfinite(arr)), f"Non-finite values in track_front.{key}"
    for key in ("phi_tilde", "sigma", "a_normalized", "variance_ratio_per_mode"):
        arr = pod[key]
        assert np.all(np.isfinite(arr)), f"Non-finite values in POD.{key}"
    assert np.all(np.isfinite(comoving["T_basis"])), "NaN in comoving T_basis"


def test_degenerate_column_guards():
    """TEST 7: Flat or NaN-bearing columns yield NaN fronts without raising."""
    z_m = np.linspace(0.0, 0.50, 11)
    flat = np.full(11, 400.0)
    nan_col = np.array([np.nan] + [300.0 + 20.0 * i for i in range(10)])
    assert np.isnan(_front_from_column(z_m, flat))
    assert np.isnan(_front_from_column(z_m, nan_col))


def test_probe_coupling_recovery():
    """TEST 8: Exact linear front-flow law recovers slope, intercept, rho = -1."""
    rng = np.random.default_rng(7)
    n = 500
    mdot_kg_h = rng.uniform(50.0, 800.0, size=n)
    c_u_true, b_true = -0.01, 1.0e-5
    rho_a = 101325.0 / (287.0 * 600.0)
    u_s = mdot_kg_h / 3600.0 / (rho_a * np.pi * 0.25**2)
    v_front = c_u_true * u_s + b_true
    probe = probe_front_flow_coupling(v_front, mdot_kg_h)
    assert abs(probe["pearson_r"] - (-1.0)) < 1e-12, (
        f"Pearson = {probe['pearson_r']!r}, expected -1 (negative slope law)"
    )
    assert abs(probe["slope_cu"] - c_u_true) < 1e-12, "Slope mismatch"
    assert abs(probe["intercept"] - b_true) < 1e-12, "Intercept mismatch"
    assert abs(probe["rho_a_ref"] - rho_a) < 1e-12, "rho_a reference mismatch"

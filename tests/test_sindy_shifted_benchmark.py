"""Tests for Phase S3 forward integration, inverse transform, and benchmark.

Covers (delegation QUALITY CHECKLIST items):
  - Integrator accuracy vs an analytic decay solution with chunked checkpoints
    and zero NaN/Inf (binding Section 8 gate, TEST 1).
  - Hard NaN/Inf guard on trajectories (TEST 2).
  - Inverse-transform round-trip identity on synthetic data at <= 1e-6
    relative error (TEST 3).
  - Metric bookkeeping on synthetic fields with a known constant offset
    (TEST 4).
  - baseline_v2 reproduction through the R1-A protocol path within 1e-3 K of
    the frozen v2-oficial artifact and the 2.0953 K anchor (TEST 5,
    integration test; loads the experimental record).

Synthetic-regime notes (Sanity Check 6): the analytic-decay case uses a stable
diagonal L well inside the dissipative cone; the round-trip case uses smooth
single-mode shapes sampled densely enough that double-PCHIP interpolation
error sits far below the asserted relative tolerance.
"""

import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.sindy_shifted_benchmark import (
    BASELINE_V2_ANCHOR_K,
    WENDY_NPZ,
    assert_finite_trajectory,
    compute_baseline_v2_r1a,
    compute_rmse,
    f2_front_closure,
    integrate_comoving_ode,
    inverse_transform,
)
from src.load_altayr import load_experiment

DT_SYN = 10.0
NT_SYN = 501


def test_integrator_accuracy_and_nan_gate():
    """TEST 1: Chunked Radau tracks analytic decay <=1e-8 rel; zero NaN/Inf."""
    lam = np.array([-0.5, -1.0, -2.0])
    L = np.diag(lam)
    b = np.zeros(3)
    g = np.zeros(3)
    c = np.zeros(3)
    t = np.arange(NT_SYN) * DT_SYN
    a0 = np.array([1.0, -2.0, 0.5])
    u_in = np.zeros(NT_SYN)
    out = integrate_comoving_ode(L, b, g, c, t, a0, u_in, chunk_steps=97)
    expected = a0[np.newaxis, :] * np.exp(lam[np.newaxis, :] * t[:, np.newaxis])
    rel = float(np.max(np.abs(out["a_sim"] - expected)) / np.max(np.abs(expected)))
    assert rel <= 1.0e-8, f"Analytic decay relative error {rel:.3e} > 1e-8"
    assert out["nan_inf_count"] == 0
    assert out["n_chunks"] == int(np.ceil((NT_SYN - 1) / 97))
    assert all(p == "Radau" for p in out["solver_paths"])


def test_nan_guard_raises_on_nonfinite():
    """TEST 2: assert_finite_trajectory raises on NaN input and passes clean."""
    clean = np.ones((10, 3))
    dirty = clean.copy()
    dirty[4, 1] = np.nan
    assert assert_finite_trajectory(clean, "clean") == 0
    try:
        assert_finite_trajectory(dirty, "dirty")
    except AssertionError as exc:
        assert "dirty" in str(exc)
    else:
        raise AssertionError("NaN trajectory did not raise")


def _synthetic_round_trip_case() -> dict:
    """Build a smooth single-mode comoving field with dense grids."""
    n_zeta, n_z = 401, 401
    zeta = np.linspace(-0.05, 0.05, n_zeta)
    z_phys = np.linspace(0.05, 0.45, n_z)
    t_mean = 300.0 + 200.0 * zeta / 0.1
    phi = np.sin(2.0 * np.pi * zeta / 0.1)
    sigma = np.array([7.5])
    nt = 25
    t_s = np.arange(nt) * DT_SYN
    zf = 0.20 + 1.0e-4 * t_s
    a_truth = 0.8 + 0.1 * np.cos(t_s / 500.0)
    return {
        "zeta": zeta, "z_phys": z_phys, "t_mean": t_mean, "phi": phi[None, :],
        "sigma": sigma, "zf": zf, "a": a_truth[:, None], "t_s": t_s,
    }


def test_inverse_transform_round_trip_identity():
    """TEST 3: inverse_transform matches the analytic physical field <=1e-6 rel."""
    case = _synthetic_round_trip_case()
    field = inverse_transform(
        case["a"], case["zf"], case["zeta"], case["t_mean"], case["phi"],
        case["sigma"], case["z_phys"],
    )
    zeta_eval = case["z_phys"][np.newaxis, :] - case["zf"][:, np.newaxis]
    covered = np.abs(zeta_eval) <= 0.05
    expected = (
        300.0 + 200.0 * zeta_eval / 0.1
        + case["a"] * case["sigma"][0] * np.sin(2.0 * np.pi * zeta_eval / 0.1)
    )
    diff = np.abs(field - expected)[covered]
    denom = float(np.max(np.abs(expected[covered])))
    rel = float(np.max(diff)) / denom
    assert rel <= 1.0e-6, f"Round-trip relative error {rel:.3e} > 1e-6"
    outside = ~covered
    assert np.all(~np.isfinite(field[outside])), "Uncovered points must be NaN"


def test_metric_bookkeeping_constant_offset():
    """TEST 4: RMSE recovers a constant offset exactly under a known mask."""
    model = np.full((6, 4), 100.0)
    reference = np.full((6, 4), 103.5)
    mask = np.zeros((6, 4), dtype=bool)
    mask[1:4, 1:3] = True
    rmse = compute_rmse(model, reference, mask)
    assert abs(rmse - 3.5) <= 1.0e-12, f"RMSE {rmse} != 3.5"
    closure = f2_front_closure(
        np.array([0.0, 0.1, 0.2, 0.1, 0.0]), 10.0, z0_m=0.2, c_u=2.4e-5
    )
    assert closure[0] == 0.2
    assert np.all(np.diff(closure) >= 0.0), "Positive c_u must not decrease z_f"


def test_baseline_v2_r1a_reproduction():
    """TEST 5: R1-A protocol reproduces frozen baseline_v2 within 1e-3 K."""
    data = load_experiment(
        os.path.join(PROJECT_ROOT, "Ensayos ALTAYR Colab Chile",
                     "Ensayos con relleno", "20260514-102739-.txt"),
        subsample=10,
        filter_errors=True,
    )
    result = compute_baseline_v2_r1a(data)
    wendy = np.load(WENDY_NPZ, allow_pickle=True)
    frozen = float(wendy["con_relleno_baseline_pod"])
    delta_frozen = abs(result["baseline_v2_K"] - frozen)
    delta_anchor = abs(result["baseline_v2_K"] - BASELINE_V2_ANCHOR_K)
    assert delta_frozen <= 1.0e-3, (
        f"baseline_v2 drift vs frozen artifact: {delta_frozen:.3e} K"
    )
    assert delta_anchor <= 1.0e-3, (
        f"baseline_v2 drift vs anchor: {delta_anchor:.3e} K"
    )

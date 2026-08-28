"""Tests for weak-form WSINDy-ODE modal identification (src.sindy_wsindy_modal).

Covers:
  - Unit-integral C^1 temporal bump properties
  - Exact coefficient recovery through the FULL pipeline
    (weak assembly + lambda_0 sweep + bootstrap stability selection)
    on a known damped linear system driven by a smooth input
  - Dissipativity ladder: auditor flags an unstable L; penalized refit
    restores max Re lam_i(L) <= -1e-5
  - Trivial-collapse guard rejects zero-term candidates
  - Zero-NaN/Inf policy on assembled weak systems
  - F2 segment-wise probe segment detection and pooled correlation
"""

import os
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.sindy_wsindy_modal import (
    EPS_DISS,
    GateViolationError,
    N_PARAMS_MODE,
    assemble_Lbgc,
    bootstrap_wsindy,
    build_weak_system,
    bump_and_derivative,
    detect_inlet_column,
    enforce_dissipativity,
    f2_segmentwise_probe,
    fit_models_at_thresholds,
    reconstruct_retained_mask,
    select_lambda0,
    superficial_velocity,
)

DT_S = 10.0


def _u_drive(t: float) -> float:
    """Smooth multi-scale exogenous input shared by the synthetic tests."""
    return float(
        np.sin(2.0 * np.pi * t / 850.0)
        + 0.6 * np.sin(2.0 * np.pi * t / 2100.0 + 1.2)
        + 0.4 * np.sin(2.0 * np.pi * t / 5300.0 + 0.3)
        + 0.05 * np.sin(2.0 * np.pi * t / 170.0 + 0.7)
    )


def _simulate_linear_system(
    L: np.ndarray,
    b: np.ndarray,
    g: np.ndarray,
    c: np.ndarray,
    t_eval: np.ndarray,
    u_func=_u_drive,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate da/dt = L a + b u + g (u * a) + c with a smooth u(t)."""

    def rhs(t: float, a: np.ndarray) -> np.ndarray:
        u_val = u_func(t)
        return L @ a + b * u_val + g * (u_val * a) + c

    sol = solve_ivp(
        rhs, (float(t_eval[0]), float(t_eval[-1])), np.zeros(L.shape[0]),
        method="RK45", rtol=1e-10, atol=1e-12, t_eval=t_eval,
    )
    assert sol.success
    return sol.y.T, rhs


def test_bump_unit_integral_and_c1_taper():
    """TEST 1: psi integrates to unity; psi and psi' vanish at support edges."""
    half_width = 30.0
    dense = np.linspace(-half_width, half_width, 200001)
    psi, dpsi = bump_and_derivative(dense, 0.0, half_width, p=4)
    integral = float(np.trapz(psi, dense))
    assert abs(integral - 1.0) < 1e-8, f"int psi dx = {integral}, expected 1"
    edge = half_width - 1e-9
    psi_e, dpsi_e = bump_and_derivative(
        np.array([-edge, edge]), 0.0, half_width, p=4
    )
    assert np.allclose(psi_e, 0.0, atol=1e-12)
    assert np.allclose(dpsi_e, 0.0, atol=1e-12)
    outside = bump_and_derivative(np.array([half_width + 1.0]), 0.0, half_width)
    assert np.allclose(outside[0], 0.0) and np.allclose(outside[1], 0.0)


def test_full_pipeline_exact_recovery():
    """TEST 2: full pipeline recovers all coefficients to <= 1e-3 relative."""
    rng = np.random.default_rng(7)
    L_true = np.array([
        [-0.0080, 0.0024, -0.0016],
        [0.0020, -0.0120, 0.0012],
        [-0.0008, 0.0016, -0.0060],
    ])
    b_true = np.array([0.35, -0.22, 0.12])
    g_true = np.array([0.0030, -0.0025, 0.0020])
    c_true = np.array([0.20, -0.15, 0.10])
    t_eval = np.arange(0.0, 20000.0 + DT_S, DT_S)
    a_traj, _rhs = _simulate_linear_system(
        L_true, b_true, g_true, c_true, t_eval, u_func=_u_drive
    )
    del rng

    u_seq = np.array([_u_drive(float(tt)) for tt in t_eval])
    system = build_weak_system(a_traj, u_seq, t_eval)
    theta_true = np.column_stack(
        [L_true[:, 0], L_true[:, 1], L_true[:, 2], b_true, g_true, c_true]
    )
    selection = select_lambda0(system, a_traj.std(axis=0))
    thetas, supports, _rmses = fit_models_at_thresholds(
        system, selection["thresholds"]
    )
    theta_hat = np.asarray(thetas)
    for k in range(theta_hat.shape[0]):
        assert supports[k].sum() >= 3, f"mode {k}: {int(supports[k].sum())} terms"
        for j in range(N_PARAMS_MODE):
            rel = abs(theta_hat[k, j] - theta_true[k, j]) / abs(theta_true[k, j])
            assert rel <= 1e-3, (
                f"mode {k} term {j}: hat={theta_hat[k, j]:.6e} "
                f"true={theta_true[k, j]:.6e} rel={rel:.2e}"
            )
    assert np.all(np.isfinite(theta_hat))


def test_dissipativity_ladder_flags_and_enforces():
    """TEST 3: auditor flags Re lam > 0; refit pulls max Re lam <= -1e-5.

    Targets are generated exactly from a known coefficient set on a rich,
    well-conditioned weak system (deliberately unstable L), isolating the
    ladder mechanics from trajectory degeneracy.
    """
    rng = np.random.default_rng(19)
    nt = 1200
    t_eval = np.arange(nt) * DT_S
    grid = np.linspace(0.0, t_eval[-1], 6000)

    def make_wave() -> tuple[object, float]:
        phase = rng.uniform(0.0, 2.0 * np.pi, size=8)
        freq = rng.uniform(1.0 / 4000.0, 1.0 / 300.0, size=8)
        amp = rng.uniform(0.5, 1.5, size=8)

        def wave(t: float) -> float:
            return float(np.sum(amp * np.sin(2.0 * np.pi * freq * t + phase)))

        return wave, float(amp.mean())

    waves = [make_wave()[0] for _ in range(2)]
    sig = np.array([[w(float(tt)) for tt in t_eval] for w in waves]).T
    u_seq = np.interp(t_eval, grid, np.sin(grid / 450.0))
    del grid
    system = build_weak_system(sig, u_seq, t_eval)
    theta_true = np.array([
        [0.08, 0.01, 0.30, 0.05, 0.02],
        [0.02, -0.04, -0.18, -0.03, 0.03],
    ])
    for k in range(2):
        th_norm = theta_true[k] * system["col_norms"][k]
        system["b"][k] = system["G_norm"][k] @ th_norm
    thresholds = np.full(2, 1e-6)
    thetas, supports, _rmse = fit_models_at_thresholds(system, thresholds)
    L_fit = assemble_Lbgc(thetas)[0]
    pre_max = float(np.linalg.eigvals(L_fit).real.max())
    assert pre_max > -EPS_DISS, "auditor setup: fitted L unexpectedly stable"
    assert np.allclose(L_fit[0, 0], 0.08, atol=1e-6)
    result = enforce_dissipativity(system, thetas, supports)
    assert result["path"] != "step1_accept"
    post_L = assemble_Lbgc(result["thetas"])[0]
    post_max = float(np.linalg.eigvals(post_L).real.max())
    assert post_max <= -EPS_DISS, f"post-refit max Re lam = {post_max:.3e}"
    assert result["audit"]["max_real"] == post_max


def test_trivial_collapse_guard_rejects_zero_term_models():
    """TEST 4: an all-collapsing sweep raises; mixed sweeps skip bad candidates."""
    L_true = np.array([[-0.05, 0.01], [0.008, -0.04]])
    b_arr = np.array([0.3, -0.2])
    g_arr = np.array([0.01, -0.008])
    c_arr = np.array([0.05, -0.04])

    def u_of(t: float) -> float:
        return 0.8 * _u_drive(t)

    def rhs(t: float, a: np.ndarray) -> np.ndarray:
        u_val = u_of(t)
        return L_true @ a + b_arr * u_val + g_arr * (u_val * a) + c_arr

    t_eval = np.arange(0.0, 6000.0 + DT_S, DT_S)
    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), np.zeros(2),
                    method="RK45", rtol=1e-10, atol=1e-12, t_eval=t_eval)
    a_traj = sol.y.T
    u_seq = np.array([u_of(float(tt)) for tt in t_eval])
    system = build_weak_system(a_traj, u_seq, t_eval)
    sigma_bar = a_traj.std(axis=0)
    with pytest.raises(GateViolationError):
        select_lambda0(system, sigma_bar, sweep=np.array([1e9]))
    picked = select_lambda0(
        system, sigma_bar, sweep=np.array([1e9, 1e-3]), n_bootstraps=20
    )
    assert picked["selected"] == pytest.approx(1e-3)


def test_weak_system_finite_outputs():
    """TEST 5: zero-NaN/Inf policy on bumps, quadrature rows, and kappa."""
    rng = np.random.default_rng(3)
    nt = 900
    t_eval = np.arange(nt) * DT_S
    grid = np.linspace(0.0, t_eval[-1], 4000)
    smooth = np.vstack([
        np.interp(t_eval, grid, np.sin(grid / 90.0) + 0.3 * np.sin(grid / 700.0)),
        np.interp(t_eval, grid, np.cos(grid / 130.0)),
        np.interp(t_eval, grid, 0.5 * np.sin(grid / 300.0 + 1.0)),
    ]).T
    del rng
    u_seq = np.interp(t_eval, grid, np.sin(grid / 500.0))
    system = build_weak_system(smooth, u_seq, t_eval)
    for k in range(3):
        assert np.all(np.isfinite(system["G_norm"][k]))
        assert np.all(np.isfinite(system["b"][k]))
    assert np.isfinite(system["kappa_global"])
    p_inc, sup_all = bootstrap_wsindy(
        system, np.full(3, 1e-4), n_bootstraps=10
    )
    assert p_inc.shape == (N_PARAMS_MODE, 3)
    assert all(len(rep) == 3 for rep in sup_all)
    assert np.all((p_inc >= 0.0) & (p_inc <= 1.0))


def test_f2_segment_probe_logic():
    """TEST 6: segment detection, min-length filter, pooled demeaned rho."""
    rng = np.random.default_rng(11)
    nt = 400
    t_grid = np.arange(nt) * 10.0
    mdot = np.full(nt, -40.0)
    mdot[50:290] = 60.0 + 25.0 * np.sin(2.0 * np.pi * t_grid[50:290] / 900.0)
    mdot[310:360] = 70.0 + 20.0 * np.sin(2.0 * np.pi * t_grid[310:360] / 700.0 + 0.5)
    phases = np.full(nt, "standby", dtype="<U16")
    phases[(mdot > 10.0)] = "discharge_forced"
    u_s = superficial_velocity(mdot, rho_a=0.5884)
    v_front = 0.002 * (u_s / np.abs(u_s).max()) + 1e-9 * rng.normal(size=nt)
    out = f2_segmentwise_probe(v_front, mdot, phases, rho_a=0.5884)
    assert [sg["n"] for sg in out["segments"]] == [240, 50]
    assert len(out["rho_values"]) == 2
    assert out["rho_values"][0] > 0.999
    assert out["verdict"] == "PROMOTE_F2"

    v_uncorr = 1e-3 * rng.normal(size=nt)
    out2 = f2_segmentwise_probe(v_uncorr, mdot, phases, rho_a=0.5884)
    assert out2["verdict"] == "F2_BURIED"
    assert abs(out2["rho_pooled"]) < 0.7
    with pytest.raises(ValueError):
        flat_mdot = np.full(nt, -40.0)
        f2_segmentwise_probe(v_front, flat_mdot, phases, rho_a=0.5884)


def test_retained_mask_rule_and_inlet_detection():
    """TEST 7: mask feasibility rule and inlet-column setpoint guard."""
    z_front = np.array([0.05, 0.16, 0.34, 0.45, 0.25])
    t_weighted = np.ones((5, 11))
    mask = reconstruct_retained_mask(z_front, t_weighted, z_max_m=0.50)
    assert mask.tolist() == [False, True, True, False, True]
    nan_row = t_weighted.copy()
    nan_row[2, 3] = np.nan
    mask2 = reconstruct_retained_mask(z_front, nan_row, z_max_m=0.50)
    assert not mask2[2]

    nt = 500
    T = rng_setpoint(nt)
    col = detect_inlet_column(T)
    assert col in (1, 2, 3, 4)


def test_exact_recovery_at_w600_support():
    """TEST 8: exact recovery survives a 600 s test-function support.

    Guards weak-system assembly (window placement, quadrature, column
    normalization) against support-scaling bugs at the largest DIAGNOSTIC
    multi-scale sweep width; same known-coefficient synthetic as TEST 2.
    Uses n_gl=16 because quadrature RESOLUTION (not assembly) limits the
    8-node rule when a 170 s input component sits inside a 600 s window
    (measured coefficient bias: 4.5e-1 at n_gl=8 -> 8.5e-5 at n_gl=16).
    """
    L_true = np.array([
        [-0.0080, 0.0024, -0.0016],
        [0.0020, -0.0120, 0.0012],
        [-0.0008, 0.0016, -0.0060],
    ])
    b_true = np.array([0.35, -0.22, 0.12])
    g_true = np.array([0.0030, -0.0025, 0.0020])
    c_true = np.array([0.20, -0.15, 0.10])
    t_eval = np.arange(0.0, 20000.0 + DT_S, DT_S)
    a_traj, _rhs = _simulate_linear_system(
        L_true, b_true, g_true, c_true, t_eval, u_func=_u_drive
    )
    u_seq = np.array([_u_drive(float(tt)) for tt in t_eval])
    system = build_weak_system(
        a_traj, u_seq, t_eval, stride_s=300.0, w_support_s=600.0, n_gl=16
    )
    assert system["n_windows"] >= 30
    selection = select_lambda0(system, a_traj.std(axis=0))
    thetas, supports, _rmses = fit_models_at_thresholds(
        system, selection["thresholds"]
    )
    theta_hat = np.asarray(thetas)
    theta_true = np.column_stack(
        [L_true[:, 0], L_true[:, 1], L_true[:, 2], b_true, g_true, c_true]
    )
    for k in range(theta_hat.shape[0]):
        assert supports[k].sum() >= 3, f"mode {k}: {int(supports[k].sum())} terms"
        for j in range(N_PARAMS_MODE):
            rel = abs(theta_hat[k, j] - theta_true[k, j]) / abs(theta_true[k, j])
            assert rel <= 1e-3, (
                f"mode {k} term {j}: hat={theta_hat[k, j]:.6e} "
                f"true={theta_true[k, j]:.6e} rel={rel:.2e}"
            )
    assert np.all(np.isfinite(theta_hat))


def rng_setpoint(nt: int) -> np.ndarray:
    """Fixture matrix whose column 0 is a piecewise-constant setpoint."""
    rng = np.random.default_rng(5)
    T = rng.normal(100.0, 5.0, size=(nt, 5))
    T[:, 0] = 350.0
    return T

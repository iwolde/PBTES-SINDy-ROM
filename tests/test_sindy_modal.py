"""Tests for src.sindy_modal: library construction, STLSQ discovery,
and forward integration of identified modal ODE systems.
"""
import time

import numpy as np
from scipy.signal import savgol_filter

from src.sindy_modal import (
    build_modal_library,
    build_integrated_library,
    build_pruned_physical_library,
    discover_modal_ode,
    discover_modal_ode_pipeline,
    normalize_modal_space,
    refine_trajectory_ode,
    rescale_coefficients,
    simulate_modal_ode,
    verify_ode_stability,
    _build_modal_theta_loc,
    _eval_feature,
)


def run_tests() -> bool:
    """Run all SINDy modal module tests. Returns True if all pass."""
    all_ok = True

    # =================================================================
    # TEST 1 — build_modal_library shapes and constant term
    # =================================================================
    np.random.seed(1)
    nt, r = 200, 2
    coeffs = np.random.randn(nt, r) * np.array([100.0, 50.0])
    u = np.random.randn(nt) * 10.0 + 50.0
    T_in = np.random.randn(nt) * 100.0 + 400.0

    Theta, names = build_modal_library(
        coeffs, u, T_in, poly_order=3, input_order=2,
        include_cross_terms=True, include_constant=True,
    )

    try:
        assert Theta.shape[0] == nt, (
            f"Theta n_rows {Theta.shape[0]}, expected {nt}"
        )
        assert len(names) == Theta.shape[1], (
            f"names length {len(names)} != Theta cols {Theta.shape[1]}"
        )
        # r=2, poly=3, input=2, cross, constant:
        # A: 2*3=6, B: 1+2=3, C: 2*5=10, D: 5, E: 1 => 25
        expected_n_terms = 6 + 3 + 10 + 5 + 1
        assert Theta.shape[1] == expected_n_terms, (
            f"Theta n_terms {Theta.shape[1]}, expected {expected_n_terms}"
        )
        const_idx = names.index("1")
        assert np.allclose(Theta[:, const_idx], 1.0), (
            "Constant column is not all ones"
        )
        a1_idx = names.index("a_1")
        assert np.allclose(Theta[:, a1_idx], coeffs[:, 0]), (
            "a_1 column does not match coeffs[:, 0]"
        )
        print(
            f"TEST 1 PASSED: build_modal_library shapes -- "
            f"Theta {Theta.shape}, {len(names)} features"
        )
    except AssertionError as e:
        print(f"TEST 1 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 1b — Feature naming convention
    # =================================================================
    try:
        assert "a_1" in names
        assert "a_2" in names
        assert "a_1^2" in names
        assert "a_1^3" in names
        assert "a_1*a_2" in names
        assert "a_1^2*a_2" in names
        assert "a_2^2*a_1" in names
        assert "a_1*u" in names
        assert "a_1*T_in" in names
        assert "a_1*u^2" in names
        assert "a_1*T_in^2" in names
        assert "a_1*u*T_in" in names
        assert "u" in names
        assert "u^2" in names
        assert "T_in" in names
        assert "T_in^2" in names
        assert "u*T_in" in names
        assert "1" in names
        print("TEST 1b PASSED: Feature naming convention")
    except AssertionError as e:
        print(f"TEST 1b FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 1c — build_modal_library with input_order=1 gates higher-order inputs
    # =================================================================
    Theta_io1, names_io1 = build_modal_library(
        coeffs, u, T_in, poly_order=2, input_order=1,
        include_cross_terms=False, include_constant=False,
    )
    try:
        # A: a_1, a_2, a_1^2, a_2^2 = 4
        # C (input=1): a_1*u, a_2*u, a_1*T_in, a_2*T_in = 4
        # D (input=1): u, T_in = 2
        # Total = 4 + 4 + 2 = 10
        expected = 10
        assert Theta_io1.shape[1] == expected, (
            f"Theta_io1 n_terms {Theta_io1.shape[1]}, expected {expected}"
        )
        assert "1" not in names_io1, "Constant should be excluded"
        assert "u^2" not in names_io1, "u^2 should be excluded at input_order=1"
        assert "T_in^2" not in names_io1, "T_in^2 should be excluded"
        assert "u*T_in" not in names_io1, "u*T_in should be excluded"
        assert "a_1*u^2" not in names_io1, "a_1*u^2 should be excluded"
        print(
            f"TEST 1c PASSED: input_order=1 gates inputs -- "
            f"{len(names_io1)} features"
        )
    except AssertionError as e:
        print(f"TEST 1c FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 1d — Shape validation errors
    # =================================================================
    try:
        try:
            build_modal_library(coeffs, u[:10], T_in)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
        try:
            build_modal_library(coeffs, u, T_in[:10])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
        print("TEST 1d PASSED: Shape validation errors")
    except AssertionError as e:
        print(f"TEST 1d FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 2 — STLSQ recovers exact coefficients on clean minimal library
    # =================================================================
    np.random.seed(42)
    nt_syn = 500
    t_syn = np.linspace(0, 10, nt_syn)
    u_syn = np.random.randn(nt_syn) * 5.0 + 50.0

    # Generate modal coefficients with known structure
    a1 = 100.0 * np.exp(-0.5 * t_syn) + 10.0 * np.sin(2.0 * t_syn)
    a2 = 50.0 * np.exp(-0.8 * t_syn)

    # Analytical derivatives (no noise)
    da1_dt = -0.5 * a1 + 0.1 * u_syn + 2.0
    da2_dt = 0.3 * a1 - 0.8 * a2

    # Build minimal library with only true terms
    Theta_syn = np.column_stack([
        a1, a2, u_syn, np.ones(nt_syn),
    ])
    names_syn = ["a_1", "a_2", "u", "1"]
    dcoeffs_dt = np.column_stack([da1_dt, da2_dt])

    xi, xi_sim, selected = discover_modal_ode(
        dcoeffs_dt, Theta_syn, names_syn,
        threshold=0.5, normalize_columns=True,
    )

    try:
        nz1 = sum(abs(xi_sim[:, 0]) > 1e-10)
        nz2 = sum(abs(xi_sim[:, 1]) > 1e-10)

        a1_idx = names_syn.index("a_1")
        a2_idx = names_syn.index("a_2")
        u_idx = names_syn.index("u")
        c_idx = names_syn.index("1")

        coeff_a1_mode1 = xi_sim[a1_idx, 0]
        coeff_u = xi_sim[u_idx, 0]
        coeff_c = xi_sim[c_idx, 0]
        coeff_a2_mode1 = xi_sim[a2_idx, 0]

        coeff_a1_mode2 = xi_sim[a1_idx, 1]
        coeff_a2_mode2 = xi_sim[a2_idx, 1]

        # Mode 1: a_1, u, 1 active; a_2 zero
        assert nz1 == 3, f"Mode 1: {nz1} active terms, expected 3"
        assert abs(coeff_a1_mode1 - (-0.5)) < 1e-6, (
            f"a_1 coeff = {coeff_a1_mode1:.8f}, expected -0.5"
        )
        assert abs(coeff_u - 0.1) < 1e-6, (
            f"u coeff = {coeff_u:.8f}, expected 0.1"
        )
        assert abs(coeff_c - 2.0) < 1e-6, (
            f"const coeff = {coeff_c:.8f}, expected 2.0"
        )
        assert abs(coeff_a2_mode1) < 1e-10, (
            f"a_2 in mode 1 should be 0, got {coeff_a2_mode1:.2e}"
        )

        # Mode 2: a_1, a_2 active; u, 1 zero
        assert nz2 == 2, f"Mode 2: {nz2} active terms, expected 2"
        assert abs(coeff_a1_mode2 - 0.3) < 1e-6, (
            f"Mode 2 a_1 = {coeff_a1_mode2:.8f}, expected 0.3"
        )
        assert abs(coeff_a2_mode2 - (-0.8)) < 1e-6, (
            f"Mode 2 a_2 = {coeff_a2_mode2:.8f}, expected -0.8"
        )

        print(
            f"TEST 2 PASSED: STLSQ exact recovery -- "
            f"mode1: a_1={coeff_a1_mode1}, u={coeff_u}, 1={coeff_c}; "
            f"mode2: a_1={coeff_a1_mode2}, a_2={coeff_a2_mode2}"
        )
    except AssertionError as e:
        print(f"TEST 2 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 3 — Forward integration on known linear system
    # =================================================================
    # da/dt = -0.7*a  with analytical soln a(t) = a0*exp(-0.7*t)
    nt_ode = 200
    t_ode = np.linspace(0, 5, nt_ode)
    a_true = 100.0 * np.exp(-0.7 * t_ode)
    u_zero = np.zeros(nt_ode)
    T_in_zero = np.zeros(nt_ode)

    coeffs_ode = a_true.reshape(-1, 1)

    # Build library with only a_1 and constant
    Theta_ode, names_ode = build_modal_library(
        coeffs_ode, u_zero, T_in_zero, poly_order=1, input_order=1,
        include_cross_terms=False, include_constant=True,
    )

    smoothed = savgol_filter(a_true, window_length=15, polyorder=3)
    dcoeffs_dt_ode = np.gradient(smoothed, t_ode).reshape(-1, 1)

    xi_o, xi_sim_o, selected_o = discover_modal_ode(
        dcoeffs_dt_ode, Theta_ode, names_ode,
        threshold=1e-4, normalize_columns=True,
    )

    a_pred = simulate_modal_ode(
        xi_sim_o, names_ode,
        t_span=(0.0, 5.0),
        a0=np.array([100.0]),
        u_func=lambda t: 0.0,
        T_in_func=lambda t: 0.0,
        t_eval=t_ode,
    )

    rmse_integration = float(
        np.sqrt(np.mean((a_true - a_pred[:, 0]) ** 2))
    )

    a1_idx_o = names_ode.index("a_1")
    coeff_recovered = xi_sim_o[a1_idx_o, 0]

    try:
        assert rmse_integration < 1e-2, (
            f"Integration RMSE = {rmse_integration:.2e}, expected < 1e-2"
        )
        assert abs(coeff_recovered - (-0.7)) < 0.05, (
            f"Recovered coeff = {coeff_recovered:.4f}, expected ~ -0.7"
        )
        print(
            f"TEST 3 PASSED: Forward integration -- "
            f"RMSE = {rmse_integration:.2e}, "
            f"recovered coeff = {coeff_recovered:.4f}"
        )
    except AssertionError as e:
        print(f"TEST 3 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 4 — STLSQ with high threshold yields sparse model
    # =================================================================
    xi_h, xi_sim_h, selected_h = discover_modal_ode(
        dcoeffs_dt_ode, Theta_ode, names_ode,
        threshold=1.0, normalize_columns=True,
    )
    try:
        n_nz = np.sum(np.abs(xi_sim_h) > 1e-10)
        assert n_nz <= 2, (
            f"High threshold should yield <= 2 active terms, got {n_nz}"
        )
        print(
            f"TEST 4 PASSED: High threshold sparsity -- {n_nz} active terms"
        )
    except AssertionError as e:
        print(f"TEST 4 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 5 — _eval_feature handles all formats
    # =================================================================
    a_test = np.array([10.0, 20.0, 30.0])
    u_test = 50.0
    Tin_test = 400.0

    try:
        assert _eval_feature("1", a_test, u_test, Tin_test) == 1.0
        assert _eval_feature("a_1", a_test, u_test, Tin_test) == 10.0
        assert _eval_feature("a_2", a_test, u_test, Tin_test) == 20.0
        assert _eval_feature("a_1^2", a_test, u_test, Tin_test) == 100.0
        assert _eval_feature("a_1^3", a_test, u_test, Tin_test) == 1000.0
        assert _eval_feature("u", a_test, u_test, Tin_test) == 50.0
        assert _eval_feature("u^2", a_test, u_test, Tin_test) == 2500.0
        assert _eval_feature("T_in", a_test, u_test, Tin_test) == 400.0
        assert _eval_feature("T_in^2", a_test, u_test, Tin_test) == 160000.0
        assert _eval_feature("a_1*a_2", a_test, u_test, Tin_test) == 200.0
        assert _eval_feature("a_1^2*a_2", a_test, u_test, Tin_test) == 2000.0
        assert _eval_feature("a_1*u", a_test, u_test, Tin_test) == 500.0
        assert _eval_feature("a_1*T_in", a_test, u_test, Tin_test) == 4000.0
        assert _eval_feature("a_1*u^2", a_test, u_test, Tin_test) == 25000.0
        assert _eval_feature("a_1*T_in^2", a_test, u_test, Tin_test) == 1600000.0
        assert _eval_feature("a_1*u*T_in", a_test, u_test, Tin_test) == 200000.0
        assert _eval_feature("u*T_in", a_test, u_test, Tin_test) == 20000.0
        print("TEST 5 PASSED: _eval_feature handles all formats")
    except AssertionError as e:
        print(f"TEST 5 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 6 — _build_modal_theta_loc reconstructs library row
    # =================================================================
    try:
        row = _build_modal_theta_loc(a_test, u_test, Tin_test, names_syn)
        assert row.shape == (len(names_syn),), (
            f"theta_row shape {row.shape}, expected ({len(names_syn)},)"
        )
        assert np.isfinite(row).all(), "theta_row contains NaN or inf"
        print(
            f"TEST 6 PASSED: _build_modal_theta_loc -- "
            f"shape {row.shape}, all finite"
        )
    except AssertionError as e:
        print(f"TEST 6 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 7 — Column normalization is effective
    # =================================================================
    coeffs_scale = np.random.randn(200, 2) * np.array([1e4, 1e1])
    u_scale = np.ones(200) * 50.0
    Tin_scale = np.ones(200) * 400.0

    Theta_scale, names_scale = build_modal_library(
        coeffs_scale, u_scale, Tin_scale,
        poly_order=2, input_order=2,
        include_cross_terms=False, include_constant=True,
    )

    col_norms = np.linalg.norm(Theta_scale, axis=0)
    norm_ratio = np.max(col_norms) / (np.min(col_norms) + 1e-12)

    try:
        assert norm_ratio > 1000, (
            f"Column norm ratio {norm_ratio:.1f}, expected > 1000"
        )
        print(
            f"TEST 7 PASSED: Column scale disparity -- "
            f"max/min norm ratio = {norm_ratio:.1f}"
        )
    except AssertionError as e:
        print(f"TEST 7 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 8 — discover_modal_ode rejects shape mismatches
    # =================================================================
    try:
        try:
            discover_modal_ode(
                dcoeffs_dt_ode[:10, :], Theta_ode, names_ode,
            )
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
        print("TEST 8 PASSED: Shape mismatch detection")
    except AssertionError as e:
        print(f"TEST 8 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 9 — simulate_modal_ode rejects wrong a0 shape
    # =================================================================
    try:
        try:
            simulate_modal_ode(
                xi_sim_o, names_ode,
                t_span=(0.0, 1.0),
                a0=np.array([1.0, 2.0]),
                u_func=lambda t: 0.0,
                T_in_func=lambda t: 0.0,
            )
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
        print("TEST 9 PASSED: a0 shape mismatch detection")
    except AssertionError as e:
        print(f"TEST 9 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 10 — r=3 library with poly=3, input=2 produces 39 terms
    # =================================================================
    coeffs3 = np.random.randn(100, 3)
    u3 = np.random.randn(100) * 10.0 + 50.0
    Tin3 = np.random.randn(100) * 100.0 + 400.0

    Theta3, names3 = build_modal_library(
        coeffs3, u3, Tin3, poly_order=3, input_order=2,
        include_cross_terms=True, include_constant=True,
    )

    try:
        # A: 3*3=9, B: 3+6=9, C: 3*5=15, D: 5, E: 1 = 39
        assert Theta3.shape[1] == 39, (
            f"r=3 library has {Theta3.shape[1]} terms, expected 39"
        )
        assert np.isfinite(Theta3).all(), "Library contains NaN or inf"
        print(
            f"TEST 10 PASSED: r=3 library has {Theta3.shape[1]} terms"
        )
    except AssertionError as e:
        print(f"TEST 10 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 11 — r=5 library term count
    # =================================================================
    coeffs5 = np.random.randn(100, 5)
    u5 = np.random.randn(100) * 10.0 + 50.0
    Tin5 = np.random.randn(100) * 100.0 + 400.0

    Theta5, names5 = build_modal_library(
        coeffs5, u5, Tin5, poly_order=3, input_order=2,
        include_cross_terms=True, include_constant=True,
    )

    try:
        # A: 5*3=15, B: 10+20=30, C: 5*5=25, D: 5, E: 1 = 76
        expected = 15 + 30 + 25 + 5 + 1
        assert Theta5.shape[1] == expected, (
            f"r=5 library has {Theta5.shape[1]} terms, expected {expected}"
        )
        print(
            f"TEST 11 PASSED: r=5 library has {Theta5.shape[1]} terms"
        )
    except AssertionError as e:
        print(f"TEST 11 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 12 — simulate_modal_ode BDF fallback on stiff-like input
    # =================================================================
    try:
        a_pred_fallback = simulate_modal_ode(
            xi_sim_o, names_ode,
            t_span=(0.0, 5.0),
            a0=np.array([100.0]),
            u_func=lambda t: 0.0,
            T_in_func=lambda t: 0.0,
            t_eval=t_ode,
            method="RK45",
        )
        assert a_pred_fallback.shape[0] == len(t_ode), (
            f"Output has {a_pred_fallback.shape[0]} rows, "
            f"expected {len(t_ode)}"
        )
        print("TEST 12 PASSED: Forward integration with explicit method")
    except AssertionError as e:
        print(f"TEST 12 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 13 — build_pruned_physical_library r=3 shape (nt, 17)
    # =================================================================
    np.random.seed(131)
    nt13 = 150
    r3 = 3
    coeffs13 = np.random.randn(nt13, r3) * np.array([5000.0, 1000.0, 100.0])
    u13 = np.random.randn(nt13) * 200.0 + 600.0
    T_in13 = np.random.randn(nt13) * 100.0 + 400.0
    T_wall13 = np.random.randn(nt13) * 80.0 + 300.0

    Theta13, names13 = build_pruned_physical_library(
        coeffs13, u13, T_in13, T_wall13,
    )

    try:
        assert Theta13.shape[0] == nt13, (
            f"Theta rows {Theta13.shape[0]}, expected {nt13}"
        )
        assert Theta13.shape[1] == 17, (
            f"r=3 pruned library has {Theta13.shape[1]} terms, expected 17"
        )
        assert len(names13) == 17, (
            f"names length {len(names13)}, expected 17"
        )
        print(
            f"TEST 13 PASSED: build_pruned_physical_library r=3 -- "
            f"Theta {Theta13.shape}"
        )
    except AssertionError as e:
        print(f"TEST 13 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 14 — build_pruned_physical_library r=5 shape (nt, 30)
    # =================================================================
    np.random.seed(141)
    nt14 = 150
    r5 = 5
    coeffs14 = np.random.randn(nt14, r5) * np.array(
        [5000.0, 1000.0, 200.0, 50.0, 10.0]
    )
    u14 = np.random.randn(nt14) * 200.0 + 600.0
    T_in14 = np.random.randn(nt14) * 100.0 + 400.0
    T_wall14 = np.random.randn(nt14) * 80.0 + 300.0

    Theta14, names14 = build_pruned_physical_library(
        coeffs14, u14, T_in14, T_wall14,
    )

    try:
        assert Theta14.shape[0] == nt14, (
            f"Theta rows {Theta14.shape[0]}, expected {nt14}"
        )
        assert Theta14.shape[1] == 30, (
            f"r=5 pruned library has {Theta14.shape[1]} terms, expected 30"
        )
        assert len(names14) == 30, (
            f"names length {len(names14)}, expected 30"
        )
        print(
            f"TEST 14 PASSED: build_pruned_physical_library r=5 -- "
            f"Theta {Theta14.shape}"
        )
    except AssertionError as e:
        print(f"TEST 14 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 15 — Excluded term verification (u^2, T_in^2 etc. absent)
    # =================================================================
    excluded_terms = [
        "u^2", "T_in^2",
        "a_1*u^2", "a_2*u^2", "a_1*T_in^2", "a_2*T_in^2",
        "a_1*u*T_in", "a_2*u*T_in",
        "a_1^2*a_2", "a_2^2*a_1",
        "a_1^3", "a_2^3", "a_3^3",
    ]
    # Use a library with r=3 and check all excluded terms
    np.random.seed(151)
    nt15 = 100
    r15 = 3
    coeffs15 = np.random.randn(nt15, r15) * np.array([5000.0, 1000.0, 100.0])
    u15 = np.random.randn(nt15) * 200.0 + 600.0
    T_in15 = np.random.randn(nt15) * 100.0 + 400.0
    T_wall15 = np.random.randn(nt15) * 80.0 + 300.0

    Theta15, names15 = build_pruned_physical_library(
        coeffs15, u15, T_in15, T_wall15,
    )
    names_set = set(names15)

    try:
        violations = [t for t in excluded_terms if t in names_set]
        assert len(violations) == 0, (
            f"Excluded terms present in pruned library: {violations}"
        )
        # Verify key physical terms ARE present
        assert "a_1" in names_set
        assert "a_2" in names_set
        assert "a_3" in names_set
        assert "a_1*a_2" in names_set
        assert "a_1*a_3" in names_set
        assert "a_2*a_3" in names_set
        assert "u*a_1" in names_set
        # Verify no diagonal self-product terms (a_i*a_i)
        diag_terms = ["a_1*a_1", "a_2*a_2", "a_3*a_3"]
        diag_found = [t for t in diag_terms if t in names_set]
        assert len(diag_found) == 0, (
            f"Diagonal self-products should be absent: {diag_found}"
        )
        assert "u" in names_set
        assert "T_in" in names_set
        assert "T_wall" in names_set
        assert "a_1*T_wall" in names_set
        assert "1" in names_set
        print("TEST 15 PASSED: No excluded terms in pruned library")
    except AssertionError as e:
        print(f"TEST 15 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 16 — normalize_modal_space: coeffs_tilde = coeffs / sigma_k
    # =================================================================
    np.random.seed(161)
    nt16 = 100
    r16 = 3
    coeffs16 = np.random.randn(nt16, r16) * np.array(
        [10000.0, 500.0, 30.0]
    )
    sigma16 = np.array([10000.0, 500.0, 30.0], dtype=np.float64)
    u16 = np.random.randn(nt16) * 200.0 + 600.0
    T_in16 = np.random.randn(nt16) * 100.0 + 400.0
    T_wall16 = np.random.randn(nt16) * 80.0 + 300.0

    norm16 = normalize_modal_space(
        coeffs16, sigma16, u16, T_in16, T_wall16,
    )

    try:
        coeffs_tilde_expected = coeffs16 / sigma16[np.newaxis, :]
        assert np.allclose(
            norm16["coeffs_tilde"], coeffs_tilde_expected, atol=1e-12
        ), "coeffs_tilde != coeffs / sigma_k"
        assert np.allclose(norm16["sigma_k"], sigma16), "sigma_k mismatch"
        print(
            "TEST 16 PASSED: normalize_modal_space -- "
            "coeffs_tilde = coeffs / sigma_k"
        )
    except AssertionError as e:
        print(f"TEST 16 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 17 — normalize_modal_space: z-scored inputs mean ~0, std ~1
    # =================================================================
    try:
        for key, label in [
            ("u_hat", "u_hat"), ("T_in_hat", "T_in_hat"),
            ("T_wall_hat", "T_wall_hat"),
        ]:
            vals = norm16[key]
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals))
            assert abs(mean_val) < 1e-12, (
                f"{label} mean = {mean_val:.2e}, expected ~0"
            )
            assert abs(std_val - 1.0) < 1e-12, (
                f"{label} std = {std_val:.8f}, expected ~1.0"
            )
        print(
            "TEST 17 PASSED: normalize_modal_space -- "
            "z-scored inputs mean=0, std=1"
        )
    except AssertionError as e:
        print(f"TEST 17 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 18 — rescale_coefficients: linear term rescaling
    # =================================================================
    np.random.seed(181)
    r18 = 3
    sigma18 = np.array([10.0, 5.0, 1.0], dtype=np.float64)
    n_terms18 = 5
    Xi_tilde18 = np.ones((n_terms18, r18), dtype=np.float64)

    feature_names18 = ["a_1", "a_2", "a_3", "u", "1"]

    norm_dict18 = {
        "u_std": 100.0,
        "T_in_std": 50.0,
        "T_wall_std": 25.0,
        "sigma_k": sigma18,
    }

    Xi_sim18 = rescale_coefficients(
        Xi_tilde18, sigma18, norm_dict18, feature_names18,
    )

    try:
        # a_1 -> mode 0: sigma_0 / sigma_0 = 1.0
        assert abs(Xi_sim18[0, 0] - 1.0) < 1e-12, (
            f"a_1->mode0: expected 1.0, got {Xi_sim18[0, 0]:.8f}"
        )
        # a_1 -> mode 1: sigma_1 / sigma_0 = 5.0/10.0 = 0.5
        assert abs(Xi_sim18[0, 1] - 0.5) < 1e-12, (
            f"a_1->mode1: expected 0.5, got {Xi_sim18[0, 1]:.8f}"
        )
        # a_1 -> mode 2: sigma_2 / sigma_0 = 1.0/10.0 = 0.1
        assert abs(Xi_sim18[0, 2] - 0.1) < 1e-12, (
            f"a_1->mode2: expected 0.1, got {Xi_sim18[0, 2]:.8f}"
        )
        # a_2 -> mode 0: sigma_0 / sigma_1 = 10.0/5.0 = 2.0
        assert abs(Xi_sim18[1, 0] - 2.0) < 1e-12, (
            f"a_2->mode0: expected 2.0, got {Xi_sim18[1, 0]:.8f}"
        )
        # a_2 -> mode 2: sigma_2 / sigma_1 = 1.0/5.0 = 0.2
        assert abs(Xi_sim18[1, 2] - 0.2) < 1e-12, (
            f"a_2->mode2: expected 0.2, got {Xi_sim18[1, 2]:.8f}"
        )
        # u -> mode 0: sigma_0 / u_std = 10.0/100.0 = 0.1
        assert abs(Xi_sim18[3, 0] - 0.1) < 1e-12, (
            f"u->mode0: expected 0.1, got {Xi_sim18[3, 0]:.8f}"
        )
        # 1 -> mode 0: sigma_0 = 10.0
        assert abs(Xi_sim18[4, 0] - 10.0) < 1e-12, (
            f"1->mode0: expected 10.0, got {Xi_sim18[4, 0]:.8f}"
        )
        # 1 -> mode 2: sigma_2 = 1.0
        assert abs(Xi_sim18[4, 2] - 1.0) < 1e-12, (
            f"1->mode2: expected 1.0, got {Xi_sim18[4, 2]:.8f}"
        )
        print("TEST 18 PASSED: rescale_coefficients linear term rescaling")
    except AssertionError as e:
        print(f"TEST 18 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 19 — build_pruned_physical_library: condition number < 1000
    # =================================================================
    np.random.seed(191)
    nt19 = 500
    r19 = 5

    # Gaussian random data with variance decay across modes (physical)
    coeffs_raw19 = np.random.randn(nt19, r19) * np.array(
        [3000.0, 1000.0, 300.0, 100.0, 30.0], dtype=np.float64
    )
    sigma19 = np.std(coeffs_raw19, axis=0).astype(np.float64)

    u19 = np.random.randn(nt19) * 200.0 + 600.0
    T_in19 = np.random.randn(nt19) * 100.0 + 400.0
    T_wall19 = np.random.randn(nt19) * 80.0 + 300.0

    # Build library with normalized coefficients (operational pipeline)
    coeffs_tilde19 = coeffs_raw19 / sigma19[np.newaxis, :]
    Theta19, names19 = build_pruned_physical_library(
        coeffs_tilde19, u19, T_in19, T_wall19,
    )

    cond19 = float(np.linalg.cond(Theta19))

    try:
        assert cond19 < 1000.0, (
            f"Condition number {cond19:.1f} >= 1000"
        )
        print(
            f"TEST 19 PASSED: Condition number {cond19:.1f} < 1000 "
            f"(r=5 synthetic)"
        )
    except AssertionError as e:
        print(f"TEST 19 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 20 — build_pruned_physical_library shape validation
    # =================================================================
    np.random.seed(201)
    nt20 = 100
    r20 = 2
    coeffs20 = np.random.randn(nt20, r20)
    u20 = np.random.randn(nt20)
    T_in20 = np.random.randn(nt20)
    T_wall20 = np.random.randn(nt20)

    try:
        try:
            build_pruned_physical_library(coeffs20, u20[:10], T_in20, T_wall20)
            assert False, "Should have raised ValueError for bad u shape"
        except ValueError:
            pass
        try:
            build_pruned_physical_library(coeffs20, u20, T_in20[:10], T_wall20)
            assert False, "Should have raised ValueError for bad T_in shape"
        except ValueError:
            pass
        try:
            build_pruned_physical_library(coeffs20, u20, T_in20, T_wall20[:10])
            assert False, "Should have raised ValueError for bad T_wall shape"
        except ValueError:
            pass
        print("TEST 20 PASSED: build_pruned_physical_library shape validation")
    except AssertionError as e:
        print(f"TEST 20 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 21 — build_integrated_library: verify shapes
    # =================================================================
    np.random.seed(211)
    nt21 = 200
    window21 = 5
    r21 = 2
    t21 = np.linspace(0, 20, nt21)
    dt21 = t21[1] - t21[0]
    a1_21 = 100.0 * np.exp(-0.1 * t21)
    a2_21 = 50.0 * np.exp(-0.2 * t21)
    Theta21 = np.column_stack([
        a1_21, a2_21, np.random.randn(nt21), np.ones(nt21),
    ]).astype(np.float64)

    I21, D21 = build_integrated_library(Theta21, dt21, window21, r=r21)

    try:
        M_expected = nt21 - window21
        assert I21.shape[0] == M_expected, (
            f"I_Theta rows {I21.shape[0]}, expected {M_expected}"
        )
        assert I21.shape[1] == Theta21.shape[1], (
            f"I_Theta cols {I21.shape[1]}, expected {Theta21.shape[1]}"
        )
        assert D21.shape[0] == M_expected, (
            f"Delta_a rows {D21.shape[0]}, expected {M_expected}"
        )
        assert D21.shape[1] == r21, (
            f"Delta_a cols {D21.shape[1]}, expected {r21}"
        )
        print(
            f"TEST 21 PASSED: build_integrated_library shapes -- "
            f"M={M_expected}, n_terms={Theta21.shape[1]}, r={r21}"
        )
    except AssertionError as e:
        print(f"TEST 21 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 22 — build_integrated_library: constant column = window*dt
    # =================================================================
    np.random.seed(221)
    nt22 = 100
    window22 = 10
    r22 = 1
    dt22 = 0.5
    Theta22 = np.column_stack([
        np.sin(np.linspace(0, 10, nt22)),
        np.ones(nt22),
    ]).astype(np.float64)

    I22, D22 = build_integrated_library(Theta22, dt22, window22, r=r22)

    try:
        delta_t = window22 * dt22
        assert np.allclose(I22[:, 1], delta_t), (
            f"Constant column values: min={I22[:,1].min():.6f}, "
            f"max={I22[:,1].max():.6f}, expected all {delta_t}"
        )
        print(
            f"TEST 22 PASSED: Constant column = {delta_t} (window*dt)"
        )
    except AssertionError as e:
        print(f"TEST 22 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 23 — build_integrated_library: verify integral against
    #           manual trapezoidal computation
    # =================================================================
    np.random.seed(231)
    nt23 = 80
    dt23 = 0.3
    t23 = np.arange(nt23) * dt23
    window23 = 8
    r23 = 1

    f23 = np.sin(2.0 * np.pi * 0.1 * t23)
    Theta23 = np.column_stack([f23, np.ones(nt23)]).astype(np.float64)

    I23, _D23 = build_integrated_library(Theta23, dt23, window23, r=r23)

    try:
        for m in range(nt23 - window23):
            segment = f23[m : m + window23 + 1]
            expected = 0.0
            for i in range(len(segment) - 1):
                expected += 0.5 * (segment[i] + segment[i + 1]) * dt23
            assert np.allclose(
                I23[m, 0], expected, atol=1e-10, rtol=1e-10
            ), (
                f"Row {m}: I={I23[m, 0]:.12e}, "
                f"manual={expected:.12e}"
            )
        print(
            "TEST 23 PASSED: Integral values match manual "
            "trapezoidal computation"
        )
    except AssertionError as e:
        print(f"TEST 23 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 24 — discover_modal_ode_pipeline: synthetic recovery
    # =================================================================
    np.random.seed(241)
    nt24 = 500
    dt24 = 0.1
    t24 = np.arange(nt24) * dt24
    u24 = 50.0 + 5.0 * np.sin(0.5 * t24)

    # True system: da1/dt = -0.5*a1 + 0.1*u, da2/dt = 0.3*a1 - 0.8*a2
    from scipy.integrate import solve_ivp

    def _rhs_24(t, a):
        a1v, a2v = a
        u_val = 50.0 + 5.0 * np.sin(0.5 * t)
        da1 = -0.5 * a1v + 0.1 * u_val
        da2 = 0.3 * a1v - 0.8 * a2v
        return [da1, da2]

    sol24 = solve_ivp(
        _rhs_24, (0.0, t24[-1]), [100.0, 50.0],
        t_eval=t24, method="RK45", rtol=1e-10, atol=1e-12,
    )
    a1_true = sol24.y[0, :].astype(np.float64)
    a2_true = sol24.y[1, :].astype(np.float64)

    # Analytical derivatives
    da1_true = -0.5 * a1_true + 0.1 * u24
    da2_true = 0.3 * a1_true - 0.8 * a2_true

    # Build Theta with columns [a_1, a_2, u, 1]
    Theta24 = np.column_stack([
        a1_true, a2_true, u24, np.ones(nt24),
    ]).astype(np.float64)
    names24 = ["a_1", "a_2", "u", "1"]
    dcoeffs24 = np.column_stack([da1_true, da2_true]).astype(np.float64)

    result24 = discover_modal_ode_pipeline(
        Theta24, dcoeffs24, names24, B=100, P_crit=0.80, seed=241,
    )

    try:
        xi_sim24 = result24["xi_sim"]
        a1_idx24 = names24.index("a_1")
        a2_idx24 = names24.index("a_2")
        u_idx24 = names24.index("u")
        c_idx24 = names24.index("1")

        # Mode 1: -0.5*a_1 + 0.1*u + 0*1
        coeff_a1_m1 = xi_sim24[a1_idx24, 0]
        coeff_u_m1 = xi_sim24[u_idx24, 0]
        coeff_c_m1 = xi_sim24[c_idx24, 0]
        coeff_a2_m1 = xi_sim24[a2_idx24, 0]

        assert abs(coeff_a1_m1 - (-0.5)) < 1e-3, (
            f"Mode 1 a_1: {coeff_a1_m1:.6f}, expected -0.5"
        )
        assert abs(coeff_u_m1 - 0.1) < 1e-3, (
            f"Mode 1 u: {coeff_u_m1:.6f}, expected 0.1"
        )
        assert abs(coeff_a2_m1) < 1e-3, (
            f"Mode 1 a_2 should be ~0, got {coeff_a2_m1:.6f}"
        )

        # Mode 2: 0.3*a_1 - 0.8*a_2
        coeff_a1_m2 = xi_sim24[a1_idx24, 1]
        coeff_a2_m2 = xi_sim24[a2_idx24, 1]
        coeff_u_m2 = xi_sim24[u_idx24, 1]

        assert abs(coeff_a1_m2 - 0.3) < 1e-3, (
            f"Mode 2 a_1: {coeff_a1_m2:.6f}, expected 0.3"
        )
        assert abs(coeff_a2_m2 - (-0.8)) < 1e-3, (
            f"Mode 2 a_2: {coeff_a2_m2:.6f}, expected -0.8"
        )
        assert abs(coeff_u_m2) < 1e-3, (
            f"Mode 2 u should be ~0, got {coeff_u_m2:.6f}"
        )

        print(
            f"TEST 24 PASSED: Synthetic recovery -- "
            f"Mode1: a_1={coeff_a1_m1:.4f}, u={coeff_u_m1:.4f}; "
            f"Mode2: a_1={coeff_a1_m2:.4f}, a_2={coeff_a2_m2:.4f}"
        )
    except AssertionError as e:
        print(f"TEST 24 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 25 — discover_modal_ode_pipeline: inclusion_prob = 1.0 for
    #           true terms with clean data
    # =================================================================
    # Reuse the same clean data from TEST 24
    result25 = discover_modal_ode_pipeline(
        Theta24, dcoeffs24, names24, B=100, P_crit=0.80, seed=241,
    )

    try:
        p25 = result25["inclusion_prob"]
        a1_idx25 = names24.index("a_1")
        a2_idx25 = names24.index("a_2")
        u_idx25 = names24.index("u")

        # True terms should have inclusion ~1.0
        assert p25[a1_idx25, 0] >= 0.95, (
            f"a_1 in mode 1 inclusion: {p25[a1_idx25, 0]:.3f} < 0.95"
        )
        assert p25[u_idx25, 0] >= 0.95, (
            f"u in mode 1 inclusion: {p25[u_idx25, 0]:.3f} < 0.95"
        )
        assert p25[a1_idx25, 1] >= 0.95, (
            f"a_1 in mode 2 inclusion: {p25[a1_idx25, 1]:.3f} < 0.95"
        )
        assert p25[a2_idx25, 1] >= 0.95, (
            f"a_2 in mode 2 inclusion: {p25[a2_idx25, 1]:.3f} < 0.95"
        )

        print(
            f"TEST 25 PASSED: True term inclusion probabilities >= 0.95 -- "
            f"a_1/m1={p25[a1_idx25,0]:.2f}, u/m1={p25[u_idx25,0]:.2f}, "
            f"a_1/m2={p25[a1_idx25,1]:.2f}, a_2/m2={p25[a2_idx25,1]:.2f}"
        )
    except AssertionError as e:
        print(f"TEST 25 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 26 — discover_modal_ode_pipeline: BIC selects correct number
    #           of terms
    # =================================================================
    result26 = discover_modal_ode_pipeline(
        Theta24, dcoeffs24, names24, B=100, P_crit=0.80, seed=241,
    )

    try:
        n_terms26 = result26["n_terms_per_mode"]
        selected26 = result26["selected_terms"]

        # Mode 1: [-0.5*a_1, 0.1*u, 1] → ~3 terms
        n_mode1 = n_terms26[0]
        assert n_mode1 <= 3, (
            f"Mode 1 has {n_mode1} terms, expected <= 3"
        )
        assert "a_1" in selected26[0], (
            f"a_1 missing from mode 1: {selected26[0]}"
        )

        # Mode 2: [0.3*a_1, -0.8*a_2] → ~2 terms
        n_mode2 = n_terms26[1]
        assert 1 <= n_mode2 <= 3, (
            f"Mode 2 has {n_mode2} terms, expected 1-3"
        )
        assert "a_1" in selected26[1], (
            f"a_1 missing from mode 2: {selected26[1]}"
        )
        assert "a_2" in selected26[1], (
            f"a_2 missing from mode 2: {selected26[1]}"
        )

        print(
            f"TEST 26 PASSED: BIC term counts -- "
            f"mode1={n_mode1}, mode2={n_mode2}"
        )
    except AssertionError as e:
        print(f"TEST 26 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 27 — discover_modal_ode_pipeline: P_crit=0.99 only keeps
    #           perfectly stable terms
    # =================================================================
    result27 = discover_modal_ode_pipeline(
        Theta24, dcoeffs24, names24, B=100, P_crit=0.99, seed=241,
    )

    try:
        n27 = result27["n_terms_per_mode"]
        selected27 = result27["selected_terms"]

        # With P_crit=0.99, only perfectly stable terms survive
        # Mode 1 should still have a_1 (core dynamics), possibly u and 1
        for k in range(2):
            assert n27[k] <= 3, (
                f"Mode {k + 1}: {n27[k]} terms at P_crit=0.99, "
                f"expected <= 3"
            )

        print(
            f"TEST 27 PASSED: P_crit=0.99 term counts -- "
            f"mode1={n27[0]} ({selected27[0]}), "
            f"mode2={n27[1]} ({selected27[1]})"
        )
    except AssertionError as e:
        print(f"TEST 27 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 28 — discover_modal_ode_pipeline: output dict has all keys
    # =================================================================
    result28 = discover_modal_ode_pipeline(
        Theta24, dcoeffs24, names24, B=10, P_crit=0.80, seed=241,
    )

    try:
        required_keys = {
            "xi_sim", "active_mask", "inclusion_prob",
            "selected_terms", "n_terms_per_mode", "bic_values",
            "converged",
        }
        actual_keys = set(result28.keys())
        missing = required_keys - actual_keys
        assert len(missing) == 0, (
            f"Missing keys: {missing}"
        )
        extra = actual_keys - required_keys
        assert len(extra) == 0, (
            f"Unexpected keys: {extra}"
        )

        # Type/shape checks
        assert isinstance(result28["xi_sim"], np.ndarray), "xi_sim not ndarray"
        assert result28["xi_sim"].dtype == np.float64, "xi_sim not float64"
        assert isinstance(result28["active_mask"], np.ndarray), (
            "active_mask not ndarray"
        )
        assert result28["active_mask"].dtype == bool, "active_mask not bool"
        assert isinstance(result28["inclusion_prob"], np.ndarray), (
            "inclusion_prob not ndarray"
        )
        assert isinstance(result28["selected_terms"], list), (
            "selected_terms not list"
        )
        assert isinstance(result28["n_terms_per_mode"], list), (
            "n_terms_per_mode not list"
        )
        assert isinstance(result28["bic_values"], list), (
            "bic_values not list"
        )
        assert isinstance(result28["converged"], list), (
            "converged not list"
        )

        print(
            f"TEST 28 PASSED: Output dict has all {len(required_keys)} "
            f"required keys with correct types"
        )
    except AssertionError as e:
        print(f"TEST 28 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 29 — refine_trajectory_ode: verify convergence on simple
    #           linear system (da/dt = -0.7a)
    # =================================================================
    np.random.seed(291)
    nt29 = 200
    dt29 = 0.1
    t29 = np.arange(nt29, dtype=np.float64) * dt29
    a_true29 = 100.0 * np.exp(-0.7 * t29)
    u29 = np.zeros(nt29, dtype=np.float64)
    T_in29 = np.zeros(nt29, dtype=np.float64)
    T_wall29 = np.zeros(nt29, dtype=np.float64)

    coeffs29 = a_true29.reshape(-1, 1)
    Theta29, names29 = build_pruned_physical_library(
        coeffs29, u29, T_in29, T_wall29,
    )

    # Manual derivative
    dcoeffs29 = np.gradient(savgol_filter(a_true29, 15, 3), t29).reshape(-1, 1)

    # OLS on [a_1, 1] to get initial guess
    a1_idx29 = names29.index("a_1")
    const_idx29 = names29.index("1")
    X29 = Theta29[:, [a1_idx29, const_idx29]]
    xi_init29 = np.zeros((Theta29.shape[1], 1), dtype=np.float64)
    coef29, _, _, _ = np.linalg.lstsq(X29, dcoeffs29, rcond=None)
    xi_init29[a1_idx29, 0] = coef29.flat[0]
    xi_init29[const_idx29, 0] = coef29.flat[1]

    active_mask29 = np.zeros((Theta29.shape[1], 1), dtype=bool)
    active_mask29[a1_idx29, 0] = True
    active_mask29[const_idx29, 0] = True

    xi_refined29, info29 = refine_trajectory_ode(
        active_mask29, xi_init29, names29,
        coeffs29, t29, u29, T_in29, T_wall29,
        T_horizon=50, max_iter=50, gtol=1e-6,
    )

    try:
        coeff_a1_29 = xi_refined29[a1_idx29, 0]
        assert abs(coeff_a1_29 - (-0.7)) < 0.15, (
            f"Recovered a_1 coeff = {coeff_a1_29:.4f}, expected ~ -0.7"
        )
        assert info29["trajectory_rmse"][0] < 10.0, (
            f"Trajectory RMSE = {info29['trajectory_rmse'][0]:.4f}, "
            f"expected < 10.0"
        )
        print(
            f"TEST 29 PASSED: refine_trajectory_ode linear system -- "
            f"coeff = {coeff_a1_29:.4f}, "
            f"RMSE = {info29['trajectory_rmse'][0]:.4f}, "
            f"success = {info29['success']}"
        )
    except AssertionError as e:
        print(f"TEST 29 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 30 — Ridge regression produces finite, bounded coefficients
    #           (no NaN, no extreme values > 1e6 on clean data)
    # =================================================================
    np.random.seed(301)
    nt30 = 300
    dt30 = 0.1
    t30 = np.arange(nt30, dtype=np.float64) * dt30
    a1_30 = 100.0 * np.exp(-0.3 * t30)
    a2_30 = 50.0 * np.exp(-0.2 * t30)
    coeffs30 = np.column_stack([a1_30, a2_30]).astype(np.float64)
    u30 = np.zeros(nt30, dtype=np.float64)
    T_in30 = np.zeros(nt30, dtype=np.float64)
    T_wall30 = np.zeros(nt30, dtype=np.float64)

    Theta30, names30 = build_pruned_physical_library(
        coeffs30, u30, T_in30, T_wall30,
    )
    dcoeffs30 = np.column_stack([
        np.gradient(savgol_filter(a1_30, 15, 3), t30),
        np.gradient(savgol_filter(a2_30, 15, 3), t30),
    ]).astype(np.float64)

    from src.sindy_modal import _ridge_regression, _ridge_refit

    # Fit ridge on full library for both modes
    xi_ridge30 = _ridge_regression(Theta30, dcoeffs30, alpha=1e-3)

    try:
        assert np.all(np.isfinite(xi_ridge30)), (
            "Ridge coefficients contain NaN or Inf"
        )
        max_abs = np.max(np.abs(xi_ridge30))
        assert max_abs < 1e6, (
            f"Max abs coefficient = {max_abs:.2e}, expected < 1e6"
        )
        # Ridge should produce smaller coefficients than OLS would
        assert max_abs < 1000.0, (
            f"Max abs coefficient = {max_abs:.2e}, unexpectedly large"
        )
        print(
            f"TEST 30 PASSED: Ridge numerical stability -- "
            f"max|coeff| = {max_abs:.4f}, all finite"
        )
    except AssertionError as e:
        print(f"TEST 30 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 31 — refine_trajectory_ode: runs without error and produces
    #           finite coefficients for coupled nonlinear system
    #           (uses off-diagonal a_1*a_2 cross-term)
    # =================================================================
    np.random.seed(311)
    nt31 = 300
    dt31 = 0.1
    t31 = np.arange(nt31, dtype=np.float64) * dt31
    u31 = np.ones(nt31, dtype=np.float64) * 50.0
    T_in31 = np.ones(nt31, dtype=np.float64) * 400.0
    T_wall31 = np.ones(nt31, dtype=np.float64) * 300.0

    from scipy.integrate import solve_ivp

    def _rhs31(t_val, a):
        a1v, a2v = a
        da1 = -0.5 * a1v - 0.001 * a1v * a2v
        da2 = -0.3 * a2v + 0.1 * a1v
        return [da1, da2]

    sol31 = solve_ivp(
        _rhs31, (0.0, t31[-1]), [100.0, 50.0],
        t_eval=t31, method="RK45", rtol=1e-10, atol=1e-12,
    )
    a1_31 = sol31.y[0, :].astype(np.float64)
    a2_31 = sol31.y[1, :].astype(np.float64)
    coeffs31 = np.column_stack([a1_31, a2_31]).astype(np.float64)

    Theta31, names31 = build_pruned_physical_library(
        coeffs31, u31, T_in31, T_wall31,
    )

    a1_idx31 = names31.index("a_1")
    cross_idx31 = names31.index("a_1*a_2")
    a2_idx31 = names31.index("a_2")
    const_idx31 = names31.index("1")

    active_mask31 = np.zeros((Theta31.shape[1], 2), dtype=bool)
    active_mask31[a1_idx31, 0] = True
    active_mask31[cross_idx31, 0] = True
    active_mask31[const_idx31, 0] = True
    active_mask31[a1_idx31, 1] = True
    active_mask31[a2_idx31, 1] = True
    active_mask31[const_idx31, 1] = True

    dcoeffs31 = np.column_stack([
        np.gradient(savgol_filter(a1_31, 15, 3), t31),
        np.gradient(savgol_filter(a2_31, 15, 3), t31),
    ]).astype(np.float64)

    xi_init31 = np.zeros((Theta31.shape[1], 2), dtype=np.float64)
    for k31 in range(2):
        active_idx_k = np.flatnonzero(active_mask31[:, k31])
        coef_k, _, _, _ = np.linalg.lstsq(
            Theta31[:, active_idx_k], dcoeffs31[:, k31], rcond=None,
        )
        xi_init31[active_idx_k, k31] = coef_k

    xi_refined31, info31 = refine_trajectory_ode(
        active_mask31, xi_init31, names31,
        coeffs31, t31, u31, T_in31, T_wall31,
        T_horizon=30, max_iter=30, gtol=1e-4,
    )

    try:
        assert np.all(np.isfinite(xi_refined31)), (
            "Refined coefficients contain NaN or Inf"
        )
        cross31 = xi_refined31[cross_idx31, 0]
        assert abs(cross31) < 10.0, (
            f"a_1*a_2 coeff magnitude = {abs(cross31):.2e}, "
            f"expected < 10.0"
        )
        a1_m1 = xi_refined31[a1_idx31, 0]
        assert a1_m1 < 0.0, (
            f"a_1 coeff mode 1 = {a1_m1:.4f}, expected negative (damping)"
        )
        print(
            f"TEST 31 PASSED: Trajectory refinement runs on coupled "
            f"system -- cross_a1a2={cross31:.6e}, a1_mode1={a1_m1:.4f}"
        )
    except AssertionError as e:
        print(f"TEST 31 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 32 — refine_trajectory_ode: handles empty active_mask
    #           gracefully (returns xi_init)
    # =================================================================
    Theta32, names32 = build_pruned_physical_library(
        coeffs29, u29, T_in29, T_wall29,
    )
    empty_mask32 = np.zeros((Theta32.shape[1], 1), dtype=bool)

    xi_init32 = np.zeros((Theta32.shape[1], 1), dtype=np.float64)
    xi_init32[names32.index("a_1"), 0] = -0.5

    xi_refined32, info32 = refine_trajectory_ode(
        empty_mask32, xi_init32, names32,
        coeffs29, t29, u29, T_in29, T_wall29,
        T_horizon=10, max_iter=10,
    )

    try:
        assert np.allclose(xi_refined32, xi_init32), (
            "xi_refined should equal xi_init when active_mask is empty"
        )
        assert info32["success"] == [False], (
            f"success = {info32['success']}, expected [False]"
        )
        print("TEST 32 PASSED: Empty active_mask returns xi_init unmodified")
    except AssertionError as e:
        print(f"TEST 32 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 33 — verify_ode_stability: stable=True for decaying linear
    #           system over 5000 steps
    # =================================================================
    np.random.seed(331)
    r33 = 2
    # Create a decaying 2-mode system: da1/dt = -0.1*a1, da2/dt = -0.2*a2
    n_terms33 = 5
    xi33 = np.zeros((n_terms33, r33), dtype=np.float64)
    xi33[0, 0] = -0.1  # a_1 in mode 1
    xi33[1, 1] = -0.2  # a_2 in mode 2
    xi33[4, 0] = 0.0   # constant
    xi33[4, 1] = 0.0

    names33 = ["a_1", "a_2", "a_1*a_2", "u", "1"]

    initial33 = np.array([100.0, 50.0], dtype=np.float64)
    u33 = np.ones(100, dtype=np.float64) * 0.0
    T_in33 = np.ones(100, dtype=np.float64) * 300.0
    T_wall33 = np.ones(100, dtype=np.float64) * 300.0

    result33 = verify_ode_stability(
        xi33, names33, initial33,
        u33, T_in33, T_wall33,
        dt=0.1, T_max_steps=5000,
    )

    try:
        assert result33["stable"] is True, (
            f"Expected stable=True for decaying system"
        )
        assert result33["diverged"] is False, (
            f"Expected diverged=False"
        )
        assert result33["n_steps_completed"] == 5001, (
            f"Expected 5001 steps completed, got {result33['n_steps_completed']}"
        )
        max_exc = result33["max_excursion"]
        assert max_exc <= initial33[0] * 1.1, (
            f"max_excursion = {max_exc:.2f}, expected <= {initial33[0] * 1.1:.2f}"
        )
        print(
            f"TEST 33 PASSED: Decaying system stable -- "
            f"steps={result33['n_steps_completed']}, "
            f"max_excursion={max_exc:.2f}"
        )
    except AssertionError as e:
        print(f"TEST 33 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 34 — verify_ode_stability: diverged=True for an unstable
    #           system (da/dt = a^2, quadratic blowup)
    # =================================================================
    r34 = 2
    xi34 = np.zeros((5, r34), dtype=np.float64)
    xi34[4, 0] = 0.0  # a_2 -> mode1: coupling from a_2 (unused)
    xi34[4, 1] = 0.0  # a_1*a_1 -> mode1: 1.0 (positive self-coupling -> blowup)

    names34 = ["a_1", "a_2", "a_1*a_1", "a_1*a_2", "1"]

    # da1/dt = a1^2  (quadratic blowup: a1(t) = 1/(1/a0 - t))
    # da2/dt = 0     (constant)
    xi34[2, 0] = 1.0   # a_1*a_1 contributes to mode 1
    xi34[4, 0] = 0.0

    initial34 = np.array([0.1, 10.0], dtype=np.float64)
    u34 = np.zeros(200, dtype=np.float64)
    T_in34 = np.zeros(200, dtype=np.float64)
    T_wall34 = np.zeros(200, dtype=np.float64)

    result34 = verify_ode_stability(
        xi34, names34, initial34,
        u34, T_in34, T_wall34,
        dt=0.1, T_max_steps=2000,
    )

    try:
        assert result34["diverged"] is True, (
            f"Expected diverged=True for unstable system, got {result34}"
        )
        assert result34["n_steps_completed"] < 2001, (
            f"Expected early termination (<2001 steps), "
            f"got {result34['n_steps_completed']}"
        )
        print(
            f"TEST 34 PASSED: Unstable system diverges -- "
            f"steps={result34['n_steps_completed']}, "
            f"diverged={result34['diverged']}"
        )
    except AssertionError as e:
        print(f"TEST 34 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 35 — verify_ode_stability: max_excursion is tracked
    # =================================================================
    r35 = 1
    xi35 = np.zeros((3, r35), dtype=np.float64)
    xi35[0, 0] = -0.5  # decaying
    xi35[2, 0] = 0.0

    names35 = ["a_1", "u", "1"]
    initial35 = np.array([100.0], dtype=np.float64)
    u35 = np.zeros(50, dtype=np.float64)
    T_in35 = np.zeros(50, dtype=np.float64)
    T_wall35 = np.zeros(50, dtype=np.float64)

    result35 = verify_ode_stability(
        xi35, names35, initial35,
        u35, T_in35, T_wall35,
        dt=0.1, T_max_steps=100,
    )

    try:
        max_exc35 = result35["max_excursion"]
        assert abs(max_exc35 - 100.0) < 1e-6, (
            f"max_excursion = {max_exc35:.6f}, expected ~100.0 "
            f"(decaying from 100)"
        )
        assert result35["stable"] is True, (
            "Expected stable=True for decaying system"
        )
        print(
            f"TEST 35 PASSED: max_excursion tracked correctly -- "
            f"value = {max_exc35:.2f}"
        )
    except AssertionError as e:
        print(f"TEST 35 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 36 — verify_ode_stability: output dict has all required keys
    # =================================================================
    result36 = verify_ode_stability(
        xi33, names33, initial33,
        u33, T_in33, T_wall33,
        dt=0.1, T_max_steps=10,
    )

    try:
        required_keys36 = {
            "stable", "diverged", "n_steps_completed",
            "final_state", "max_excursion", "trajectory", "t_out",
        }
        actual_keys36 = set(result36.keys())
        missing36 = required_keys36 - actual_keys36
        assert len(missing36) == 0, (
            f"Missing keys: {missing36}"
        )
        extra36 = actual_keys36 - required_keys36
        assert len(extra36) == 0, (
            f"Unexpected keys: {extra36}"
        )
        assert isinstance(result36["stable"], bool), "stable not bool"
        assert isinstance(result36["diverged"], bool), "diverged not bool"
        assert isinstance(result36["n_steps_completed"], int), (
            "n_steps_completed not int"
        )
        assert isinstance(result36["final_state"], np.ndarray), (
            "final_state not ndarray"
        )
        assert isinstance(result36["trajectory"], np.ndarray), (
            "trajectory not ndarray"
        )
        assert isinstance(result36["t_out"], np.ndarray), (
            "t_out not ndarray"
        )
        print(
            f"TEST 36 PASSED: Output dict has all {len(required_keys36)} "
            f"required keys with correct types"
        )
    except AssertionError as e:
        print(f"TEST 36 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 37 — build_pruned_physical_library r=5 produces 30 terms
    #           (was 35 before dropping diagonal self-products)
    # =================================================================
    np.random.seed(371)
    nt37 = 100
    r37 = 5
    coeffs37 = np.random.randn(nt37, r37) * np.array(
        [5000.0, 1000.0, 200.0, 50.0, 10.0]
    )
    u37 = np.random.randn(nt37) * 200.0 + 600.0
    T_in37 = np.random.randn(nt37) * 100.0 + 400.0
    T_wall37 = np.random.randn(nt37) * 80.0 + 300.0

    Theta37, names37 = build_pruned_physical_library(
        coeffs37, u37, T_in37, T_wall37,
    )

    try:
        assert Theta37.shape[1] == 30, (
            f"r=5 pruned library has {Theta37.shape[1]} terms, expected 30"
        )
        assert len(names37) == 30, (
            f"names length {len(names37)}, expected 30"
        )
        print(
            f"TEST 37 PASSED: r=5 pruned library has {Theta37.shape[1]} "
            f"terms (30 expected, was 35)"
        )
    except AssertionError as e:
        print(f"TEST 37 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 38 — build_pruned_physical_library r=3 produces 17 terms
    #           (was 20 before dropping diagonal self-products)
    # =================================================================
    np.random.seed(381)
    nt38 = 100
    r38 = 3
    coeffs38 = np.random.randn(nt38, r38) * np.array(
        [5000.0, 1000.0, 100.0]
    )
    u38 = np.random.randn(nt38) * 200.0 + 600.0
    T_in38 = np.random.randn(nt38) * 100.0 + 400.0
    T_wall38 = np.random.randn(nt38) * 80.0 + 300.0

    Theta38, names38 = build_pruned_physical_library(
        coeffs38, u38, T_in38, T_wall38,
    )

    try:
        assert Theta38.shape[1] == 17, (
            f"r=3 pruned library has {Theta38.shape[1]} terms, expected 17"
        )
        assert len(names38) == 17, (
            f"names length {len(names38)}, expected 17"
        )
        print(
            f"TEST 38 PASSED: r=3 pruned library has {Theta38.shape[1]} "
            f"terms (17 expected, was 20)"
        )
    except AssertionError as e:
        print(f"TEST 38 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 39 — No diagonal a_i*a_i self-product terms in feature names
    #           for r=5
    # =================================================================
    try:
        diag_terms_39 = [
            "a_1*a_1", "a_2*a_2", "a_3*a_3", "a_4*a_4", "a_5*a_5",
        ]
        names_set_39 = set(names37)
        diag_found_39 = [t for t in diag_terms_39 if t in names_set_39]
        assert len(diag_found_39) == 0, (
            f"Diagonal self-product terms found: {diag_found_39}"
        )
        # Verify off-diagonal terms are present
        assert "a_1*a_2" in names_set_39, "a_1*a_2 missing"
        assert "a_1*a_3" in names_set_39, "a_1*a_3 missing"
        assert "a_4*a_5" in names_set_39, "a_4*a_5 missing"
        print(
            "TEST 39 PASSED: No diagonal a_i*a_i terms in r=5 library"
        )
    except AssertionError as e:
        print(f"TEST 39 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 40 — kappa(Theta_pruned) < 5000 on correlated POD data
    #           Uses decaying exponentials + phase-shifted sines to
    #           simulate correlated modal coefficients
    # =================================================================
    np.random.seed(401)
    nt40 = 500
    r40 = 5
    t40 = np.linspace(0, 100, nt40)

    # Correlated POD-like coefficients: different decay rates + sines
    coeffs40 = np.column_stack([
        10000.0 * np.exp(-0.3 * t40) + 500.0 * np.sin(0.5 * t40),
        3000.0 * np.exp(-0.5 * t40) + 200.0 * np.sin(1.0 * t40 + 0.5),
        1000.0 * np.exp(-0.7 * t40) + 100.0 * np.sin(1.5 * t40 + 1.0),
        200.0 * np.exp(-0.9 * t40) + 30.0 * np.sin(2.0 * t40 + 1.5),
        50.0 * np.exp(-1.1 * t40) + 5.0 * np.sin(2.5 * t40 + 2.0),
    ]).astype(np.float64)

    u40 = 600.0 + 200.0 * np.sin(0.3 * t40) + 20.0 * np.random.randn(nt40)
    T_in40 = 400.0 + 50.0 * np.sin(0.2 * t40) + 5.0 * np.random.randn(nt40)
    T_wall40 = 300.0 + 30.0 * np.sin(0.1 * t40) + 3.0 * np.random.randn(nt40)

    # Apply normalize_modal_space (operational pipeline)
    sigma40 = np.std(coeffs40, axis=0).astype(np.float64)
    norm40 = normalize_modal_space(
        coeffs40, sigma40, u40, T_in40, T_wall40,
    )

    Theta40, names40 = build_pruned_physical_library(
        norm40["coeffs_tilde"], norm40["u_hat"],
        norm40["T_in_hat"], norm40["T_wall_hat"],
    )

    kappa40 = float(np.linalg.cond(Theta40))

    try:
        assert kappa40 < 5000.0, (
            f"Condition number kappa = {kappa40:.1f} >= 5000"
        )
        assert np.isfinite(kappa40), "Condition number is not finite"
        print(
            f"TEST 40 PASSED: kappa = {kappa40:.1f} < 5000 "
            f"on correlated POD data (r=5, 30 terms)"
        )
    except AssertionError as e:
        print(f"TEST 40 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 41 — STLSQ-thresholded bootstrap produces P_jk < 1.0
    #           for at least some terms (non-degenerate inclusion)
    # =================================================================
    np.random.seed(411)
    nt41 = 500
    dt41 = 0.1
    t41 = np.arange(nt41, dtype=np.float64) * dt41
    u41 = 50.0 + 5.0 * np.sin(0.5 * t41)

    from scipy.integrate import solve_ivp

    def _rhs41(t, a):
        a1v, a2v = a
        u_val = 50.0 + 5.0 * np.sin(0.5 * t)
        da1 = -0.5 * a1v + 0.1 * u_val
        da2 = 0.3 * a1v - 0.8 * a2v
        return [da1, da2]

    sol41 = solve_ivp(
        _rhs41, (0.0, t41[-1]), [100.0, 50.0],
        t_eval=t41, method="RK45", rtol=1e-10, atol=1e-12,
    )
    a1_41 = sol41.y[0, :].astype(np.float64)
    a2_41 = sol41.y[1, :].astype(np.float64)

    da1_41 = -0.5 * a1_41 + 0.1 * u41
    da2_41 = 0.3 * a1_41 - 0.8 * a2_41

    # Build over-complete library with true terms + noise columns
    noise41 = np.random.randn(nt41)
    Theta41 = np.column_stack([
        a1_41, a2_41, u41, np.ones(nt41), noise41,
        noise41 ** 2, noise41 * a1_41,
    ]).astype(np.float64)
    names41 = ["a_1", "a_2", "u", "1", "noise", "noise^2", "noise*a_1"]
    dcoeffs41 = np.column_stack([da1_41, da2_41]).astype(np.float64)

    result41 = discover_modal_ode_pipeline(
        Theta41, dcoeffs41, names41, B=100, P_crit=0.80,
        threshold=0.01, seed=411,
    )

    try:
        p41 = result41["inclusion_prob"]

        # True terms should have high inclusion (> 0.5 for physical terms)
        a1_idx41 = names41.index("a_1")
        a2_idx41 = names41.index("a_2")
        u_idx41 = names41.index("u")
        noise_idx41 = names41.index("noise")

        # At least one true term has high inclusion
        assert p41[a1_idx41, 0] > 0.5, (
            f"a_1 mode 1 inclusion = {p41[a1_idx41, 0]:.3f}, expected > 0.5"
        )
        # At least one spurious term has low inclusion (< 1.0, non-degenerate)
        max_noisy = max(
            p41[noise_idx41, 0],
            p41[names41.index("noise^2"), 0],
            p41[names41.index("noise*a_1"), 0],
        )
        assert max_noisy < 1.0, (
            f"All spurious terms have inclusion = 1.0 "
            f"(degenerate). Max spurious P = {max_noisy:.3f}"
        )
        # At least one term has P=0 (fully excluded)
        any_zero = bool(np.any(p41 == 0.0))
        assert any_zero, (
            "No term has inclusion probability = 0.0 "
            "(threshold not working)"
        )

        print(
            f"TEST 41 PASSED: STLSQ-thresholded bootstrap non-degenerate -- "
            f"max spurious P={max_noisy:.3f}, has_zero={any_zero}"
        )
    except AssertionError as e:
        print(f"TEST 41 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 42 — STLSQ-thresholded bootstrap with threshold=1e8 zeros
    #           all terms -> P_jk = 0.0
    # =================================================================
    np.random.seed(421)
    nt42 = 300
    dt42 = 0.1
    t42 = np.arange(nt42, dtype=np.float64) * dt42
    u42 = 50.0 + 5.0 * np.sin(0.5 * t42)

    def _rhs42(t, a):
        a1v, a2v = a
        u_val = 50.0 + 5.0 * np.sin(0.5 * t)
        da1 = -0.5 * a1v + 0.1 * u_val
        da2 = 0.3 * a1v - 0.8 * a2v
        return [da1, da2]

    sol42 = solve_ivp(
        _rhs42, (0.0, t42[-1]), [100.0, 50.0],
        t_eval=t42, method="RK45", rtol=1e-10, atol=1e-12,
    )
    a1_42 = sol42.y[0, :].astype(np.float64)
    a2_42 = sol42.y[1, :].astype(np.float64)

    Theta42 = np.column_stack([
        a1_42, a2_42, u42, np.ones(nt42),
    ]).astype(np.float64)
    names42 = ["a_1", "a_2", "u", "1"]
    da1_42 = -0.5 * a1_42 + 0.1 * u42
    da2_42 = 0.3 * a1_42 - 0.8 * a2_42
    dcoeffs42 = np.column_stack([da1_42, da2_42]).astype(np.float64)

    result42 = discover_modal_ode_pipeline(
        Theta42, dcoeffs42, names42, B=50, P_crit=0.80,
        threshold=1e8, seed=421,
    )

    try:
        p42 = result42["inclusion_prob"]
        assert np.all(p42 == 0.0), (
            f"Expected all inclusion probabilities = 0.0 with huge "
            f"threshold. Max P = {np.max(p42):.6f}"
        )
        assert all(n == 0 for n in result42["n_terms_per_mode"]), (
            f"Expected 0 terms per mode with huge threshold, "
            f"got {result42['n_terms_per_mode']}"
        )
        print(
            f"TEST 42 PASSED: threshold=1e8 zeros all terms -- "
            f"all P=0.0, all n_terms=0"
        )
    except AssertionError as e:
        print(f"TEST 42 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 43 — refine_trajectory_ode with n_windows=10 completes and
    #           converges on simple linear system
    # =================================================================
    np.random.seed(431)
    nt43 = 300
    dt43 = 0.1
    t43 = np.arange(nt43, dtype=np.float64) * dt43
    a_true43 = 100.0 * np.exp(-0.7 * t43)
    u43 = np.zeros(nt43, dtype=np.float64)
    T_in43 = np.zeros(nt43, dtype=np.float64)
    T_wall43 = np.zeros(nt43, dtype=np.float64)

    coeffs43 = a_true43.reshape(-1, 1)
    Theta43, names43 = build_pruned_physical_library(
        coeffs43, u43, T_in43, T_wall43,
    )
    dcoeffs43 = np.gradient(
        savgol_filter(a_true43, 15, 3), t43,
    ).reshape(-1, 1)

    a1_idx43 = names43.index("a_1")
    const_idx43 = names43.index("1")
    xi_init43 = np.zeros((Theta43.shape[1], 1), dtype=np.float64)
    coef43, _, _, _ = np.linalg.lstsq(
        Theta43[:, [a1_idx43, const_idx43]], dcoeffs43, rcond=None,
    )
    xi_init43[a1_idx43, 0] = coef43.flat[0]
    xi_init43[const_idx43, 0] = coef43.flat[1]

    active_mask43 = np.zeros((Theta43.shape[1], 1), dtype=bool)
    active_mask43[a1_idx43, 0] = True
    active_mask43[const_idx43, 0] = True

    t_start43 = time.time()
    xi_refined43, info43 = refine_trajectory_ode(
        active_mask43, xi_init43, names43,
        coeffs43, t43, u43, T_in43, T_wall43,
        T_horizon=30, n_windows=10, max_iter=30, gtol=1e-4,
        seed=431,
    )
    elapsed43 = time.time() - t_start43

    try:
        coeff_a1_43 = xi_refined43[a1_idx43, 0]
        assert abs(coeff_a1_43 - (-0.7)) < 0.25, (
            f"Recovered a_1 coeff = {coeff_a1_43:.4f}, expected ~ -0.7"
        )
        assert elapsed43 < 5.0, (
            f"refine_trajectory_ode took {elapsed43:.2f}s, expected < 5.0s"
            f" with n_windows=10"
        )
        assert np.all(np.isfinite(xi_refined43)), (
            "Refined coefficients contain NaN or Inf"
        )
        print(
            f"TEST 43 PASSED: n_windows=10 converges in {elapsed43:.2f}s -- "
            f"coeff = {coeff_a1_43:.4f}"
        )
    except AssertionError as e:
        print(f"TEST 43 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 44 — refine_trajectory_ode n_windows=10 vs n_windows=None
    #           produce similar results (within 20% relative error)
    # =================================================================
    np.random.seed(441)
    nt44 = 200
    dt44 = 0.1
    t44 = np.arange(nt44, dtype=np.float64) * dt44
    a_true44 = 100.0 * np.exp(-0.7 * t44)
    u44 = np.zeros(nt44, dtype=np.float64)
    T_in44 = np.zeros(nt44, dtype=np.float64)
    T_wall44 = np.zeros(nt44, dtype=np.float64)

    coeffs44 = a_true44.reshape(-1, 1)
    Theta44, names44 = build_pruned_physical_library(
        coeffs44, u44, T_in44, T_wall44,
    )
    dcoeffs44 = np.gradient(
        savgol_filter(a_true44, 15, 3), t44,
    ).reshape(-1, 1)

    a1_idx44 = names44.index("a_1")
    const_idx44 = names44.index("1")
    xi_init44 = np.zeros((Theta44.shape[1], 1), dtype=np.float64)
    coef44, _, _, _ = np.linalg.lstsq(
        Theta44[:, [a1_idx44, const_idx44]], dcoeffs44, rcond=None,
    )
    xi_init44[a1_idx44, 0] = coef44.flat[0]
    xi_init44[const_idx44, 0] = coef44.flat[1]

    active_mask44 = np.zeros((Theta44.shape[1], 1), dtype=bool)
    active_mask44[a1_idx44, 0] = True
    active_mask44[const_idx44, 0] = True

    # Run with n_windows=10
    xi_refined44_n10, _info44_n10 = refine_trajectory_ode(
        active_mask44, xi_init44, names44,
        coeffs44, t44, u44, T_in44, T_wall44,
        T_horizon=30, n_windows=10, max_iter=30, gtol=1e-4,
        seed=441,
    )
    # Run with n_windows=None (all windows)
    xi_refined44_full, _info44_full = refine_trajectory_ode(
        active_mask44, xi_init44, names44,
        coeffs44, t44, u44, T_in44, T_wall44,
        T_horizon=30, n_windows=None, max_iter=30, gtol=1e-4,
        seed=441,
    )

    try:
        coeff_n10 = xi_refined44_n10[a1_idx44, 0]
        coeff_full = xi_refined44_full[a1_idx44, 0]

        rel_err = abs(coeff_n10 - coeff_full) / (abs(coeff_full) + 1e-12)
        assert rel_err < 0.20, (
            f"Relative error between n_windows=10 ({coeff_n10:.4f}) "
            f"and n_windows=None ({coeff_full:.4f}) = {rel_err:.3f} > 0.20"
        )
        print(
            f"TEST 44 PASSED: n_windows=10 vs None similar -- "
            f"coeff_10={coeff_n10:.4f}, coeff_full={coeff_full:.4f}, "
            f"rel_err={rel_err:.4f}"
        )
    except AssertionError as e:
        print(f"TEST 44 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 45 — Discovered terms change with STLSQ threshold
    #           (higher threshold = fewer terms)
    # =================================================================
    np.random.seed(451)
    nt45 = 400
    dt45 = 0.1
    t45 = np.arange(nt45, dtype=np.float64) * dt45
    u45 = 50.0 + 5.0 * np.sin(0.5 * t45)

    def _rhs45(t, a):
        a1v, a2v = a
        u_val = 50.0 + 5.0 * np.sin(0.5 * t)
        da1 = -0.5 * a1v + 0.1 * u_val
        da2 = 0.3 * a1v - 0.8 * a2v
        return [da1, da2]

    sol45 = solve_ivp(
        _rhs45, (0.0, t45[-1]), [100.0, 50.0],
        t_eval=t45, method="RK45", rtol=1e-10, atol=1e-12,
    )
    a1_45 = sol45.y[0, :].astype(np.float64)
    a2_45 = sol45.y[1, :].astype(np.float64)

    da1_45 = -0.5 * a1_45 + 0.1 * u45
    da2_45 = 0.3 * a1_45 - 0.8 * a2_45

    # Over-complete library
    Theta45 = np.column_stack([
        a1_45, a2_45, u45, a1_45 * a2_45, np.ones(nt45),
        np.random.randn(nt45), np.random.randn(nt45),
    ]).astype(np.float64)
    names45 = ["a_1", "a_2", "u", "a_1*a_2", "1", "n1", "n2"]
    dcoeffs45 = np.column_stack([da1_45, da2_45]).astype(np.float64)

    result45_low = discover_modal_ode_pipeline(
        Theta45, dcoeffs45, names45, B=100, P_crit=0.80,
        threshold=1e-4, seed=451,
    )
    result45_high = discover_modal_ode_pipeline(
        Theta45, dcoeffs45, names45, B=100, P_crit=0.80,
        threshold=0.1, seed=451,
    )

    try:
        n_low = sum(result45_low["n_terms_per_mode"])
        n_high = sum(result45_high["n_terms_per_mode"])
        assert n_high <= n_low, (
            f"Higher threshold should not increase terms: "
            f"thresh=1e-4 -> {n_low} terms, "
            f"thresh=0.1 -> {n_high} terms"
        )
        # With reasonable data, higher threshold should select fewer terms
        # (or equal if model is already sparse)
        print(
            f"TEST 45 PASSED: Threshold effect -- "
            f"thresh=1e-4: {n_low} terms, "
            f"thresh=0.1: {n_high} terms"
        )
    except AssertionError as e:
        print(f"TEST 45 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 46 — normalize_modal_space with scaling="robust":
    #           inputs have median ~ 0, IQR ~ 1
    # =================================================================
    np.random.seed(461)
    nt46 = 200
    r46 = 3
    coeffs46 = np.random.randn(nt46, r46) * np.array(
        [10000.0, 500.0, 30.0]
    )
    sigma46 = np.array([10000.0, 500.0, 30.0], dtype=np.float64)
    u46 = np.random.randn(nt46) * 200.0 + 600.0
    T_in46 = np.random.randn(nt46) * 100.0 + 400.0
    T_wall46 = np.random.randn(nt46) * 80.0 + 300.0

    norm46 = normalize_modal_space(
        coeffs46, sigma46, u46, T_in46, T_wall46, scaling="robust",
    )

    try:
        # coeffs_tilde unchanged (still / sigma_k)
        coeffs_tilde_expected = coeffs46 / sigma46[np.newaxis, :]
        assert np.allclose(
            norm46["coeffs_tilde"], coeffs_tilde_expected, atol=1e-12
        ), "coeffs_tilde changed under robust scaling"
        assert np.allclose(norm46["sigma_k"], sigma46), "sigma_k changed"

        # Inputs: median ~ 0, IQR ~ 1
        for key, label in [
            ("u_hat", "u_hat"), ("T_in_hat", "T_in_hat"),
            ("T_wall_hat", "T_wall_hat"),
        ]:
            vals = norm46[key]
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            assert abs(med) < 1e-12, (
                f"{label} median = {med:.2e}, expected ~0"
            )
            assert abs(iqr - 1.0) < 1e-12, (
                f"{label} IQR = {iqr:.8f}, expected ~1.0"
            )

        # Robust return keys
        assert "u_median" in norm46, "u_median missing from robust dict"
        assert "u_iqr" in norm46, "u_iqr missing from robust dict"
        assert "u_mean" not in norm46, "u_mean should not be in robust dict"
        assert "u_std" not in norm46, "u_std should not be in robust dict"

        print(
            "TEST 46 PASSED: Robust scaling median~0, IQR~1 -- "
            "coeffs_tilde unchanged"
        )
    except AssertionError as e:
        print(f"TEST 46 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 47 — rescale_coefficients uses IQR keys from robust scaling
    # =================================================================
    np.random.seed(471)
    r47 = 3
    sigma47 = np.array([10.0, 5.0, 1.0], dtype=np.float64)
    n_terms47 = 5
    Xi_tilde47 = np.ones((n_terms47, r47), dtype=np.float64)

    feature_names47 = ["a_1", "a_2", "a_3", "u", "1"]

    norm_dict47 = {
        "u_iqr": 100.0,
        "T_in_iqr": 50.0,
        "T_wall_iqr": 25.0,
        "sigma_k": sigma47,
    }

    Xi_sim47 = rescale_coefficients(
        Xi_tilde47, sigma47, norm_dict47, feature_names47,
    )

    try:
        # u -> mode 0: sigma_0 / u_iqr = 10.0/100.0 = 0.1
        assert abs(Xi_sim47[3, 0] - 0.1) < 1e-12, (
            f"u->mode0: expected 0.1, got {Xi_sim47[3, 0]:.8f}"
        )
        # a_1 -> mode 0: sigma_0 / sigma_0 = 1.0
        assert abs(Xi_sim47[0, 0] - 1.0) < 1e-12, (
            f"a_1->mode0: expected 1.0, got {Xi_sim47[0, 0]:.8f}"
        )
        # a_2 -> mode 0: sigma_0 / sigma_1 = 10.0/5.0 = 2.0
        assert abs(Xi_sim47[1, 0] - 2.0) < 1e-12, (
            f"a_2->mode0: expected 2.0, got {Xi_sim47[1, 0]:.8f}"
        )
        # 1 -> mode 0: sigma_0 = 10.0
        assert abs(Xi_sim47[4, 0] - 10.0) < 1e-12, (
            f"1->mode0: expected 10.0, got {Xi_sim47[4, 0]:.8f}"
        )
        print(
            "TEST 47 PASSED: rescale_coefficients with IQR keys "
            "from robust scaling"
        )
    except AssertionError as e:
        print(f"TEST 47 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 48 — build_pruned_physical_library with include_cross_terms=False:
    #           r=5 -> 20 terms, r=3 -> 14 terms (minimal Galerkin-consistent)
    # =================================================================
    np.random.seed(481)
    nt48 = 100
    r5_48 = 5
    coeffs48_r5 = np.random.randn(nt48, r5_48) * np.array(
        [5000.0, 1000.0, 200.0, 50.0, 10.0]
    )
    u48 = np.random.randn(nt48) * 200.0 + 600.0
    T_in48 = np.random.randn(nt48) * 100.0 + 400.0
    T_wall48 = np.random.randn(nt48) * 80.0 + 300.0

    Theta48_r5, names48_r5 = build_pruned_physical_library(
        coeffs48_r5, u48, T_in48, T_wall48, include_cross_terms=False,
    )

    r3_48 = 3
    coeffs48_r3 = np.random.randn(nt48, r3_48) * np.array(
        [5000.0, 1000.0, 100.0]
    )
    Theta48_r3, names48_r3 = build_pruned_physical_library(
        coeffs48_r3, u48, T_in48, T_wall48, include_cross_terms=False,
    )

    try:
        assert Theta48_r5.shape[1] == 20, (
            f"r=5 no-cross library has {Theta48_r5.shape[1]} terms, expected 20"
        )
        assert Theta48_r3.shape[1] == 14, (
            f"r=3 no-cross library has {Theta48_r3.shape[1]} terms, expected 14"
        )
        # Verify no cross-term names
        names_set48 = set(names48_r5)
        cross_patterns = ["a_1*a_2", "a_1*a_3", "a_2*a_3", "a_3*a_4", "a_4*a_5"]
        cross_found = [t for t in cross_patterns if t in names_set48]
        assert len(cross_found) == 0, (
            f"Cross-terms found with include_cross_terms=False: {cross_found}"
        )
        # Verify core terms still present
        assert "a_1" in names_set48, "a_1 missing"
        assert "u*a_1" in names_set48, "u*a_1 missing"
        assert "T_wall" in names_set48, "T_wall missing"
        assert "1" in names_set48, "1 missing"
        print(
            f"TEST 48 PASSED: include_cross_terms=False -- "
            f"r=5: {Theta48_r5.shape[1]} terms, "
            f"r=3: {Theta48_r3.shape[1]} terms"
        )
    except AssertionError as e:
        print(f"TEST 48 FAILED: {e}")
        all_ok = False

    # =================================================================
    # Summary
    # =================================================================
    if all_ok:
        print("\n=== ALL TESTS PASSED ===")
    else:
        print("\n=== SOME TESTS FAILED ===")

    return all_ok


if __name__ == "__main__":
    ok = run_tests()
    raise SystemExit(0 if ok else 1)

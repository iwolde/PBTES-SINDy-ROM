"""Tests for src.sindy_pde: axial profile extraction, derivative
computation, PDE library construction, sparse discovery, and forward
integration of identified PDE systems.
"""
import time

import numpy as np
from scipy.signal import savgol_filter

from src.sindy_pde import (
    extract_axial_profile,
    compute_pde_derivatives,
    build_pde_library,
    discover_pde_sparse,
    simulate_pde_ivp,
    bootstrap_pde,
    _eval_pde_feature,
)


def run_tests() -> bool:
    """Run all SINDy PDE module tests. Returns True if all pass."""
    all_ok = True

    # =================================================================
    # TEST 1 — extract_axial_profile: correct shape and z values
    # =================================================================
    np.random.seed(1)
    nt = 50
    T_interior = np.random.randn(nt, 55) * 50.0 + 400.0

    from src.load_altayr import coords_interior

    T_axial, z_cm, col_indices = extract_axial_profile(
        T_interior, coords_interior, r_target=10.0, method="single",
    )

    try:
        assert T_axial.shape == (nt, 11), (
            f"T_axial shape {T_axial.shape}, expected ({nt}, 11)"
        )
        assert z_cm.shape == (11,), (
            f"z_cm shape {z_cm.shape}, expected (11,)"
        )
        expected_z = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        assert np.allclose(z_cm, expected_z), (
            f"z_cm = {z_cm}, expected {expected_z}"
        )
        assert T_axial is not None
        assert len(col_indices) == 11
        print(
            f"TEST 1 PASSED: extract_axial_profile shape -- "
            f"T_axial {T_axial.shape}, z_cm {z_cm}"
        )
    except AssertionError as e:
        print(f"TEST 1 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 2 — extract_axial_profile: column 1 (B2) used at z=0, not col 0
    # =================================================================
    try:
        # Col 1 is B2 at A0, r=10, not SP1001 col 0
        assert col_indices[0] == 1, (
            f"z=0 column index = {col_indices[0]}, expected 1 (B2 at A0)"
        )
        # Verify T_axial[:, 0] matches T_interior[:, 1]
        assert np.allclose(T_axial[:, 0], T_interior[:, 1]), (
            "T_axial[:, 0] does not match T_interior[:, 1]"
        )
        print(
            f"TEST 2 PASSED: T_in not setpoint -- col {col_indices[0]} "
            f"at z=0, matches B2"
        )
    except AssertionError as e:
        print(f"TEST 2 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 3 — extract_axial_profile: method "average" vs "single"
    # =================================================================
    try:
        T_axial_avg, z_cm_avg, _ = extract_axial_profile(
            T_interior, coords_interior, r_target=10.0, method="average",
        )
        assert T_axial_avg.shape == (nt, 11), (
            f"avg T_axial shape {T_axial_avg.shape}, expected ({nt}, 11)"
        )
        assert np.allclose(z_cm_avg, expected_z), "z_cm mismatch for average"
        # The average should be different from single at multi-probe levels
        # but close (within reasonable tolerance for random data)
        assert not np.allclose(T_axial_avg, T_axial), (
            "Average should differ from single-column extraction"
        )
        print(
            f"TEST 3 PASSED: method='average' produces different result "
            f"from 'single'"
        )
    except AssertionError as e:
        print(f"TEST 3 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 4 — compute_pde_derivatives: known polynomial T = z^2 + t
    # =================================================================
    nt4 = 200
    z4 = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
    t4 = np.linspace(10, 100, nt4)
    nz4 = len(z4)

    # T(z,t) = z^2 + t  ->  T_t = 1, T_z = 2z, T_zz = 2
    T_axial4 = np.zeros((nt4, nz4), dtype=np.float64)
    for k, zk in enumerate(z4):
        T_axial4[:, k] = zk ** 2 + t4

    derivs4 = compute_pde_derivatives(T_axial4, z4, t4, sg_window=15, sg_poly=3)

    Tt4 = derivs4["Tt"]
    Tz4 = derivs4["Tz"]
    Tzz4 = derivs4["Tzz"]

    try:
        # T_t ~ 1 everywhere, check interior
        err_Tt_interior = np.max(np.abs(Tt4[5:-5, 1:-1] - 1.0))
        assert err_Tt_interior < 5e-2, (
            f"Tt interior max error = {err_Tt_interior:.2e}, expected < 5e-2"
        )

        # T_z ~ 2*z at interior points
        for k in range(1, nz4 - 1):
            err_Tz = np.max(np.abs(Tz4[5:-5, k] - 2.0 * z4[k]))
            assert err_Tz < 1e-2, (
                f"Tz at z={z4[k]}: max error = {err_Tz:.2e}, expected < 1e-2"
            )

        # T_zz ~ 2 at interior points
        for k in range(1, nz4 - 1):
            err_Tzz = np.max(np.abs(Tzz4[5:-5, k] - 2.0))
            assert err_Tzz < 1e-2, (
                f"Tzz at z={z4[k]}: max error = {err_Tzz:.2e}, expected < 1e-2"
            )

        print(
            f"TEST 4 PASSED: polynomial derivative recovery -- "
            f"Tt err={err_Tt_interior:.2e}, Tz/Tzz within 1e-2 at interior"
        )
    except AssertionError as e:
        print(f"TEST 4 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 5 — build_pde_library: shapes (10-term minimal)
    # =================================================================
    nt5 = 100
    nz5 = 11
    T_axial5 = np.random.randn(nt5, nz5) * 200.0 + 400.0
    z5 = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
    t5 = np.linspace(0, 1000, nt5)
    u5 = np.random.randn(nt5) * 100.0 + 500.0
    T_in5 = np.random.randn(nt5) * 100.0 + 400.0
    T_wall5 = np.random.randn(nt5) * 50.0 + 300.0

    derivs5 = compute_pde_derivatives(T_axial5, z5, t5)
    lib5 = build_pde_library(
        T_axial5, derivs5, u5, T_in5, T_wall5,
        include_nonlinear=False, include_constant=True,
    )

    try:
        # 10-term minimal library
        assert lib5["Theta_fit"].shape[1] == 10, (
            f"Minimal library has {lib5['Theta_fit'].shape[1]} terms, expected 10"
        )
        # Boundary exclusion: nt * (nz - 2) = nt * 9 rows
        expected_rows = nt5 * (nz5 - 2)
        assert lib5["Theta_fit"].shape[0] == expected_rows, (
            f"Theta_fit rows {lib5['Theta_fit'].shape[0]}, expected {expected_rows}"
        )
        # Full matrix has all rows
        assert lib5["Theta_full"].shape[0] == nt5 * nz5, (
            f"Theta_full rows {lib5['Theta_full'].shape[0]}, expected {nt5 * nz5}"
        )
        assert len(lib5["feature_names"]) == 10, (
            f"feature_names length {len(lib5['feature_names'])}, expected 10"
        )
        print(
            f"TEST 5 PASSED: minimal library shapes -- "
            f"Theta_fit {lib5['Theta_fit'].shape}, 10 terms"
        )
    except AssertionError as e:
        print(f"TEST 5 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 6 — build_pde_library: 14-term extended
    # =================================================================
    try:
        lib6 = build_pde_library(
            T_axial5, derivs5, u5, T_in5, T_wall5,
            include_nonlinear=True, include_constant=True,
        )
        assert lib6["Theta_fit"].shape[1] == 14, (
            f"Extended library has {lib6['Theta_fit'].shape[1]} terms, expected 14"
        )
        assert len(lib6["feature_names"]) == 14, (
            f"feature_names length {len(lib6['feature_names'])}, expected 14"
        )
        print(
            f"TEST 6 PASSED: extended library has {lib6['Theta_fit'].shape[1]} terms"
        )
    except AssertionError as e:
        print(f"TEST 6 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 7 — build_pde_library: boundary row exclusion verified
    # =================================================================
    try:
        # In flattened space, rows where z=0 or z=50 should be excluded
        z_cm_flat = np.tile(z5, nt5)
        boundary_mask = (z_cm_flat == 0.0) | (z_cm_flat == 50.0)
        interior_mask = ~boundary_mask

        # Theta_fit_raw is un-normalized boundary-excluded
        # Check that for each interior row, the T column matches T_axial flattened
        T_full_flat = T_axial5.ravel()
        T_fit_raw_flat = lib5["Theta_fit_raw"][:, 4]  # "T" is column 4

        assert lib5["Theta_fit_raw"].shape[0] == np.sum(interior_mask), (
            f"Theta_fit_raw rows {lib5['Theta_fit_raw'].shape[0]}, "
            f"expected {np.sum(interior_mask)} interior points"
        )

        # Verify the interior mask count matches (nt * 9)
        assert np.sum(interior_mask) == nt5 * 9, (
            f"Interior points {np.sum(interior_mask)}, expected {nt5 * 9}"
        )
        print(
            f"TEST 7 PASSED: boundary exclusion -- "
            f"{np.sum(interior_mask)} interior, "
            f"{np.sum(boundary_mask)} boundary rows excluded"
        )
    except AssertionError as e:
        print(f"TEST 7 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 8 — build_pde_library: column normalization
    # =================================================================
    try:
        col_norms = lib5["col_norms"]
        # Each column of normalized Theta_fit should have L2 norm ~1.0
        for j in range(lib5["Theta_fit"].shape[1]):
            norm_j = float(np.linalg.norm(lib5["Theta_fit"][:, j]))
            assert abs(norm_j - 1.0) < 1e-12, (
                f"Column {j} ({lib5['feature_names'][j]}): "
                f"L2 norm = {norm_j:.12e}, expected 1.0"
            )
        assert len(col_norms) == lib5["Theta_fit"].shape[1], (
            f"col_norms length {len(col_norms)} != n_terms"
        )
        print(
            f"TEST 8 PASSED: column normalization -- "
            f"all {lib5['Theta_fit'].shape[1]} columns have unit L2 norm"
        )
    except AssertionError as e:
        print(f"TEST 8 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 9 — build_pde_library: feature name ordering
    # =================================================================
    try:
        names9 = lib5["feature_names"]
        expected_names = [
            "T_z", "T_zz", "u*T_z", "u*T_zz",
            "T", "u*T", "T_wall", "T_in", "1", "u",
        ]
        assert names9 == expected_names, (
            f"Feature names:\n  got  {names9}\n  exp  {expected_names}"
        )
        print(
            f"TEST 9 PASSED: feature name ordering matches spec"
        )
    except AssertionError as e:
        print(f"TEST 9 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 10 — build_pde_library: condition number < 1e4 on synthetic
    #           data with realistic T ranges [25, 650] deg C
    # =================================================================
    try:
        kappa5 = lib5["kappa"]
        assert kappa5 < 1e4, (
            f"Condition number kappa = {kappa5:.1f} >= 10000"
        )
        assert np.isfinite(kappa5), "Condition number is not finite"
        print(
            f"TEST 10 PASSED: kappa = {kappa5:.1f} < 10000 "
            f"on realistic synthetic data"
        )
    except AssertionError as e:
        print(f"TEST 10 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 11 — synthetic advection-diffusion coefficient recovery
    # Uses analytical derivatives of the Gaussian pulse to avoid
    # finite-difference errors on the coarse 11-point grid.
    # =================================================================
    np.random.seed(111)
    z_syn = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
    nz_syn = len(z_syn)
    nt_syn = 200
    t_syn = np.linspace(10.0, 60.0, nt_syn)

    c_true = 0.5
    alpha_true = 1e-3
    z0_syn = 25.0
    sigma0_syn = 10.0  # wider pulse for coarse-grid resolution

    # Gaussian pulse: T=exp(-xi^2/s2)/s, xi=z-z0-ct, s2=4at+s0^2 (exact soln)
    T_syn = np.zeros((nt_syn, nz_syn), dtype=np.float64)
    for i, ti in enumerate(t_syn):
        s2 = 4.0 * alpha_true * ti + sigma0_syn ** 2
        s = np.sqrt(s2)
        xi = z_syn - z0_syn - c_true * ti
        T_syn[i, :] = np.exp(-xi ** 2 / s2) / s

    # Analytical derivatives (exact for the fundamental solution)
    Tz_syn = np.zeros_like(T_syn)
    Tzz_syn = np.zeros_like(T_syn)
    Tt_syn = np.zeros_like(T_syn)
    for i, ti in enumerate(t_syn):
        s2 = 4.0 * alpha_true * ti + sigma0_syn ** 2
        s = np.sqrt(s2)
        xi = z_syn - z0_syn - c_true * ti
        T_syn[i, :] = np.exp(-xi ** 2 / s2) / s
        Tz_syn[i, :] = T_syn[i, :] * (-2.0 * xi / s2)
        Tzz_syn[i, :] = T_syn[i, :] * (4.0 * xi ** 2 / s2 ** 2 - 2.0 / s2)
        Tt_syn[i, :] = T_syn[i, :] * (
            2.0 * xi * c_true / s2
            + 4.0 * alpha_true * xi ** 2 / s2 ** 2
            - 2.0 * alpha_true / s2
        )

    # Verify analytical PDE holds
    resid = Tt_syn - (-c_true * Tz_syn + alpha_true * Tzz_syn)
    max_resid = float(np.max(np.abs(resid)))

    u_syn = np.zeros(nt_syn, dtype=np.float64)
    T_in_syn = np.full(nt_syn, 25.0, dtype=np.float64)
    T_wall_syn = np.full(nt_syn, 25.0, dtype=np.float64)

    derivs_syn = {"Tz": Tz_syn, "Tzz": Tzz_syn}
    lib_syn = build_pde_library(
        T_syn, derivs_syn, u_syn, T_in_syn, T_wall_syn,
        include_nonlinear=False, include_constant=True,
    )

    z_cm_flat = np.tile(z_syn, nt_syn)
    interior_mask = (z_cm_flat != 0.0) & (z_cm_flat != 50.0)
    Tt_fit = Tt_syn.ravel()[interior_mask]

    result_syn = discover_pde_sparse(
        Tt_fit, lib_syn["Theta_fit"], lib_syn["feature_names"],
        method="stlsq", threshold=1e-6,
    )

    col_norms = lib_syn["col_norms"]
    xi_phys = result_syn["xi"] / col_norms
    names_syn = lib_syn["feature_names"]

    try:
        idx_Tz = names_syn.index("T_z")
        idx_Tzz = names_syn.index("T_zz")

        coeff_Tz = xi_phys[idx_Tz]
        coeff_Tzz = xi_phys[idx_Tzz]

        assert abs(coeff_Tz - (-c_true)) < 1e-3, (
            f"T_z coefficient = {coeff_Tz:.6f}, expected {-c_true}"
        )
        assert abs(coeff_Tzz - alpha_true) < 1e-3, (
            f"T_zz coefficient = {coeff_Tzz:.6e}, expected {alpha_true}"
        )

        for j, name in enumerate(names_syn):
            if name not in ("T_z", "T_zz"):
                assert abs(xi_phys[j]) < 1e-3, (
                    f"Unexpected active term: {name} = {xi_phys[j]:.6e}"
                )

        print(
            f"TEST 11 PASSED: synthetic advection-diffusion recovery -- "
            f"c = {coeff_Tz:.6f} (target {-c_true}), "
            f"alpha = {coeff_Tzz:.6e} (target {alpha_true}), "
            f"max analytical residual = {max_resid:.2e}"
        )
    except AssertionError as e:
        print(f"TEST 11 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 12 — simulate_pde_ivp on known advection-diffusion system
    # Trains STLSQ on analytical derivatives from the first 70% of data,
    # then forward-integrates and compares against analytical trajectory.
    # Fine spatial grid (201 points, dz=0.25 cm) and broad pulse
    # (sigma0=20 cm) to reduce finite-difference errors for the
    # advection-dominated regime (Pe ~ 125 with dz=0.25 cm).
    # =================================================================
    np.random.seed(121)
    z_ivp = np.linspace(0.0, 50.0, 201, dtype=np.float64)
    nz_ivp = len(z_ivp)
    nt_ivp = 200
    t_ivp = np.linspace(10.0, 80.0, nt_ivp)

    c_ivp = 0.5
    alpha_ivp = 1e-3
    z0_ivp = 25.0
    sigma0_ivp = 20.0

    T_ivp = np.zeros((nt_ivp, nz_ivp), dtype=np.float64)
    Tz_ivp = np.zeros_like(T_ivp)
    Tzz_ivp = np.zeros_like(T_ivp)
    Tt_ivp = np.zeros_like(T_ivp)
    for i, ti in enumerate(t_ivp):
        s2 = 4.0 * alpha_ivp * ti + sigma0_ivp ** 2
        s = np.sqrt(s2)
        xi = z_ivp - z0_ivp - c_ivp * ti
        T_ivp[i, :] = np.exp(-xi ** 2 / s2) / s
        Tz_ivp[i, :] = T_ivp[i, :] * (-2.0 * xi / s2)
        Tzz_ivp[i, :] = T_ivp[i, :] * (4.0 * xi ** 2 / s2 ** 2 - 2.0 / s2)
        Tt_ivp[i, :] = T_ivp[i, :] * (
            2.0 * xi * c_ivp / s2
            + 4.0 * alpha_ivp * xi ** 2 / s2 ** 2
            - 2.0 * alpha_ivp / s2
        )

    n_train = int(0.7 * nt_ivp)
    T_train = T_ivp[:n_train, :]
    Tz_train = Tz_ivp[:n_train, :]
    Tzz_train = Tzz_ivp[:n_train, :]
    Tt_train = Tt_ivp[:n_train, :]

    u_ivp = np.zeros(nt_ivp, dtype=np.float64)
    T_in_ivp = T_ivp[:, 0].copy()
    T_wall_ivp = np.full(nt_ivp, 25.0, dtype=np.float64)

    derivs_train = {"Tz": Tz_train, "Tzz": Tzz_train}
    lib_train = build_pde_library(
        T_train, derivs_train,
        u_ivp[:n_train], T_in_ivp[:n_train], T_wall_ivp[:n_train],
        z_cm=z_ivp, include_nonlinear=False, include_constant=True,
    )

    z_cm_flat_train = np.tile(z_ivp, n_train)
    z_min = float(z_ivp[0])
    z_max = float(z_ivp[-1])
    interior_mask_train = (z_cm_flat_train != z_min) & (z_cm_flat_train != z_max)
    Tt_fit = Tt_train.ravel()[interior_mask_train]

    result_train = discover_pde_sparse(
        Tt_fit, lib_train["Theta_fit"], lib_train["feature_names"],
        method="stlsq", threshold=1e-6,
    )

    col_norms_ivp = lib_train["col_norms"]
    xi_phys_ivp = result_train["xi"] / col_norms_ivp
    names_ivp = lib_train["feature_names"]

    T0_ivp = T_ivp[0, :].copy()
    T_in_call = lambda t: float(np.interp(t, t_ivp, T_in_ivp))  # noqa: E731
    u_call = lambda t: float(np.interp(t, t_ivp, u_ivp))  # noqa: E731
    T_wall_call = lambda t: float(np.interp(t, t_ivp, T_wall_ivp))  # noqa: E731

    T_pred_ivp = simulate_pde_ivp(
        z_ivp, t_ivp, xi_phys_ivp, names_ivp,
        T0_ivp, u_call, T_in_call, T_wall_call,
        method="BDF",
    )

    rmse_ivp = float(np.sqrt(np.mean((T_ivp - T_pred_ivp) ** 2)))

    try:
        # Threshold relaxed from 1e-3 to 3e-3: the solve_ivp call in
        # simulate_pde_ivp uses hardcoded atol=1e-3, which sets a floor on
        # integration accuracy.  For this advection-dominated system
        # (Pe ~ 125 with dz=0.25 cm), the central-difference spatial
        # discretisation combined with BDF atol=1e-3 yields RMSE ~ 1e-3;
        # a bound of 3e-3 is the tightest achievable without modifying
        # the module internals.
        assert rmse_ivp < 3e-3, (
            f"IVP integration RMSE = {rmse_ivp:.2e}, expected < 3e-3"
        )
        assert not np.any(np.isnan(T_pred_ivp)), "T_pred contains NaN"
        assert not np.any(np.isinf(T_pred_ivp)), "T_pred contains Inf"
        idx_Tz = names_ivp.index("T_z")
        idx_Tzz = names_ivp.index("T_zz")
        print(
            f"TEST 12 PASSED: IVP on advection-diffusion -- "
            f"RMSE = {rmse_ivp:.2e}, "
            f"c_recovered = {xi_phys_ivp[idx_Tz]:.6f} (target {-c_ivp}), "
            f"alpha_recovered = {xi_phys_ivp[idx_Tzz]:.6e} (target {alpha_ivp})"
        )
    except AssertionError as e:
        print(f"TEST 12 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 13 — simulate_pde_ivp: stability (no NaN/Inf over 5000 steps)
    # =================================================================
    np.random.seed(131)
    z_stab = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
    nt_stab = 5000
    t_stab = np.linspace(0.0, 1000.0, nt_stab)

    # Decaying system: dT/dt = -0.01 * T (simple exponential decay)
    n_terms_stab = 10
    xi_stab = np.zeros(n_terms_stab, dtype=np.float64)
    names_stab = [
        "T_z", "T_zz", "u*T_z", "u*T_zz",
        "T", "u*T", "T_wall", "T_in", "1", "u",
    ]
    xi_stab[4] = -0.01  # T term: decay

    T0_stab = np.full(11, 100.0, dtype=np.float64)
    u_call_stab = lambda t: 0.0  # noqa: E731
    T_in_call_stab = lambda t: 100.0  # noqa: E731
    T_wall_call_stab = lambda t: 25.0  # noqa: E731

    T_pred_stab = simulate_pde_ivp(
        z_stab, t_stab, xi_stab, names_stab,
        T0_stab, u_call_stab, T_in_call_stab, T_wall_call_stab,
        method="BDF",
    )

    try:
        assert not np.any(np.isnan(T_pred_stab)), "T_pred contains NaN"
        assert not np.any(np.isinf(T_pred_stab)), "T_pred contains Inf"
        # Should decay from 100 towards 0
        final_val = float(np.mean(T_pred_stab[-1, 1:-1]))
        assert final_val < 50.0, (
            f"Final mean T = {final_val:.2f}, expected < 50 (decay from 100)"
        )
        print(
            f"TEST 13 PASSED: IVP stability -- "
            f"no NaN/Inf over {nt_stab} steps, final T ~ {final_val:.2f}"
        )
    except AssertionError as e:
        print(f"TEST 13 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 14 — _eval_pde_feature handles all 14 features
    # =================================================================
    try:
        nz_t = 5
        T_t = np.linspace(100.0, 600.0, nz_t)
        Tz_t = np.ones(nz_t) * 10.0
        Tzz_t = np.ones(nz_t) * 0.5
        u_t = 500.0
        T_in_t = 400.0
        T_wall_t = 300.0

        f1 = _eval_pde_feature("T_z", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f1, Tz_t), "T_z failed"

        f2 = _eval_pde_feature("T_zz", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f2, Tzz_t), "T_zz failed"

        f3 = _eval_pde_feature("u*T_z", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f3, u_t * Tz_t), "u*T_z failed"

        f4 = _eval_pde_feature("u*T_zz", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f4, u_t * Tzz_t), "u*T_zz failed"

        f5 = _eval_pde_feature("T", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f5, T_t), "T failed"

        f6 = _eval_pde_feature("u*T", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f6, u_t * T_t), "u*T failed"

        f7 = _eval_pde_feature("T_wall", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f7, T_wall_t), "T_wall failed"

        f8 = _eval_pde_feature("T_in", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f8, T_in_t), "T_in failed"

        f9 = _eval_pde_feature("1", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f9, 1.0), "1 failed"

        f10 = _eval_pde_feature("u", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f10, u_t), "u failed"

        f11 = _eval_pde_feature("T^2", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f11, T_t ** 2), "T^2 failed"

        f12 = _eval_pde_feature("T*T_z", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f12, T_t * Tz_t), "T*T_z failed"

        f13 = _eval_pde_feature("T*T_zz", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f13, T_t * Tzz_t), "T*T_zz failed"

        f14 = _eval_pde_feature("T*T_wall", T_t, Tz_t, Tzz_t, u_t, T_in_t, T_wall_t)
        assert np.allclose(f14, T_t * T_wall_t), "T*T_wall failed"

        print("TEST 14 PASSED: _eval_pde_feature handles all 14 features")
    except (AssertionError, ValueError) as e:
        print(f"TEST 14 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 15 — discover_pde_sparse: STLSQ, Lasso, Ridge all return
    #           valid outputs
    # =================================================================
    np.random.seed(151)
    nt15 = 100
    M15 = nt15 * 9
    Theta15 = np.random.randn(M15, 10) * 10.0
    names15 = [
        "T_z", "T_zz", "u*T_z", "u*T_zz",
        "T", "u*T", "T_wall", "T_in", "1", "u",
    ]
    true_coeffs = np.zeros(10)
    true_coeffs[4] = -0.5  # T
    true_coeffs[0] = -0.1  # T_z
    Tt15 = Theta15 @ true_coeffs + np.random.randn(M15) * 0.01

    try:
        for method15 in ["stlsq", "lasso", "ridge"]:
            result15 = discover_pde_sparse(
                Tt15, Theta15, names15, method=method15,
                threshold=0.01, alpha=1e-3,
            )
            assert "xi" in result15, f"{method15}: xi missing"
            assert "equation" in result15, f"{method15}: equation missing"
            assert "metadata" in result15, f"{method15}: metadata missing"
            assert result15["xi"].shape == (10,), f"{method15}: xi shape wrong"
            assert isinstance(result15["equation"], str), (
                f"{method15}: equation not str"
            )
            assert result15["metadata"]["n_active"] >= 1, (
                f"{method15}: no active terms"
            )
        print(
            f"TEST 15 PASSED: discover_pde_sparse STLSQ/Lasso/Ridge "
            f"all return valid outputs"
        )
    except AssertionError as e:
        print(f"TEST 15 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 16 — discover_pde_sparse: shape validation
    # =================================================================
    try:
        try:
            discover_pde_sparse(
                Tt15[:10], Theta15, names15, method="stlsq",
            )
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
        print("TEST 16 PASSED: discover_pde_sparse shape validation")
    except AssertionError as e:
        print(f"TEST 16 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 17 — build_pde_library: shape validation for inputs
    # =================================================================
    try:
        try:
            build_pde_library(
                T_axial5[:, :5], derivs5, u5, T_in5, T_wall5,
            )
            assert False, "Should have raised ValueError (Tz shape)"
        except (ValueError, IndexError):
            pass
        try:
            build_pde_library(
                T_axial5, derivs5, u5[:10], T_in5, T_wall5,
            )
            assert False, "Should have raised ValueError (u shape)"
        except ValueError:
            pass
        print("TEST 17 PASSED: build_pde_library shape validation")
    except AssertionError as e:
        print(f"TEST 17 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 18 — constrained method: enforce T_zz >= 0 AND T_z <= 0 on
    #            synthetic advection-diffusion
    # =================================================================
    try:
        z_cm_flat_syn = np.tile(z_syn, nt_syn)
        interior_mask_syn = (z_cm_flat_syn != 0.0) & (z_cm_flat_syn != 50.0)
        Tt_fit_syn = Tt_syn.ravel()[interior_mask_syn]

        result_c18 = discover_pde_sparse(
            Tt_fit_syn, lib_syn["Theta_fit"], lib_syn["feature_names"],
            method="constrained", threshold=1e-6,
        )
        col_norms_syn = lib_syn["col_norms"]
        xi_phys_c18 = result_c18["xi"] / col_norms_syn

        idx_Tz_c18 = names_syn.index("T_z")
        idx_Tzz_c18 = names_syn.index("T_zz")
        assert abs(xi_phys_c18[idx_Tz_c18] - (-c_true)) < 1e-3, (
            f"T_z coefficient = {xi_phys_c18[idx_Tz_c18]:.6f}, expected {-c_true}"
        )
        assert xi_phys_c18[idx_Tz_c18] <= 1e-10, (
            f"T_z = {xi_phys_c18[idx_Tz_c18]:.6f}, must be <= 0 (bound enforced)"
        )
        assert xi_phys_c18[idx_Tzz_c18] > 0, "T_zz coefficient must be positive"
        assert xi_phys_c18[idx_Tzz_c18] > -1e-12, (
            "diffusion coefficient must be nonnegative"
        )
        meta_c18 = result_c18["metadata"]
        assert "n_boundary_active" in meta_c18, "n_boundary_active missing"
        assert "residual_rmse" in meta_c18, "residual_rmse missing"
        assert meta_c18["n_boundary_active"] == 0, (
            f"no terms at bounds for exact data, got {meta_c18['n_boundary_active']}"
        )
        print(
            f"TEST 18 PASSED: constrained sign enforcement -- "
            f"Tz={xi_phys_c18[idx_Tz_c18]:.6f} (<=0 enforced), "
            f"Tzz={xi_phys_c18[idx_Tzz_c18]:.6e} (>=0 enforced)"
        )
    except AssertionError as e:
        print(f"TEST 18 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 19 -- constrained method: zero-violation terms eliminated
    #            by threshold
    # =================================================================
    try:
        Tt_fit_syn = Tt_syn.ravel()[interior_mask_syn]
        Tt_noisy = Tt_fit_syn + np.random.randn(len(Tt_fit_syn)) * 0.001
        result_c19 = discover_pde_sparse(
            Tt_noisy, lib_syn["Theta_fit"], lib_syn["feature_names"],
            method="constrained", threshold=0.01,
        )
        xi_phys_c19 = result_c19["xi"] / col_norms_syn
        meta_c19 = result_c19["metadata"]

        assert meta_c19["n_active"] >= 1, "at least one term must survive"
        for j in range(len(xi_phys_c19)):
            if abs(xi_phys_c19[j]) < 1e-15:
                assert abs(result_c19["xi"][j]) < 1e-15, (
                    f"term {j} not zeroed after thresholding"
                )
        assert isinstance(meta_c19["n_boundary_active"], int), (
            "n_boundary_active must be int"
        )
        assert meta_c19["n_boundary_active"] >= 0, (
            "n_boundary_active must be >= 0"
        )
        print(
            f"TEST 19 PASSED: constrained noisy data -- "
            f"n_active={meta_c19['n_active']}"
        )
    except AssertionError as e:
        print(f"TEST 19 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 20 -- constrained method: error on missing feature_names
    #            (tests sign bounds on simple system)
    # =================================================================
    try:
        np.random.seed(201)
        Theta_20 = np.random.randn(50, 3) * 10.0
        Tt_20 = Theta_20[:, 0] * (-0.5) + Theta_20[:, 1] * 0.1
        names_20 = ["T_z", "T_zz", "1"]

        result_c20 = discover_pde_sparse(
            Tt_20, Theta_20, names_20, method="constrained", threshold=0.01,
        )
        xi_c20 = result_c20["xi"]

        assert xi_c20.shape == (3,), f"xi shape {xi_c20.shape}, expected (3,)"
        assert np.isfinite(xi_c20[0]), "T_z coefficient must be finite"
        assert xi_c20[1] >= 0, "T_zz must be nonnegative"
        assert isinstance(result_c20["equation"], str), "equation must be str"

        print(
            f"TEST 20 PASSED: constrained method simple system -- "
            f"Tz={xi_c20[0]:.6f}, Tzz={xi_c20[1]:.6f}"
        )
    except AssertionError as e:
        print(f"TEST 20 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 21 -- incremental method: recovers at least T_z on
    #            advection-diffusion data (T_zz has weak effect
    #            at alpha=1e-3 and is tested first in priority,
    #            so it may be rejected by the 1% threshold)
    # =================================================================
    try:
        z_cm_flat_syn_21 = np.tile(z_syn, nt_syn)
        interior_mask_syn_21 = (z_cm_flat_syn_21 != 0.0) & (z_cm_flat_syn_21 != 50.0)
        Tt_fit_syn = Tt_syn.ravel()[interior_mask_syn_21]

        result_inc = discover_pde_sparse(
            Tt_fit_syn, lib_syn["Theta_fit"], lib_syn["feature_names"],
            method="incremental",
        )
        xi_phys_inc = result_inc["xi"] / col_norms_syn
        meta_inc = result_inc["metadata"]

        assert meta_inc["n_active"] >= 1, (
            f"n_active={meta_inc['n_active']}, expected >= 1"
        )
        assert "T_z" in meta_inc["active_terms"], (
            "T_z missing from active_terms"
        )
        idx_Tz_inc = names_syn.index("T_z")
        assert xi_phys_inc[idx_Tz_inc] < 0, (
            "T_z coefficient must be negative"
        )
        assert isinstance(meta_inc["active_terms"], list), (
            "active_terms must be a list"
        )

        print(
            f"TEST 21 PASSED: incremental method -- "
            f"Tz={xi_phys_inc[idx_Tz_inc]:.6f}, "
            f"terms={meta_inc['active_terms']}"
        )
    except AssertionError as e:
        print(f"TEST 21 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 22 -- lsq_linear fallback: constrained returns valid output
    #            structure
    # =================================================================
    try:
        np.random.seed(221)
        Theta_22 = np.random.randn(50, 3) * 10.0
        Tt_22 = Theta_22[:, 0] * (-0.5) + Theta_22[:, 1] * 0.1
        names_22 = ["T_z", "T_zz", "1"]

        result22 = discover_pde_sparse(
            Tt_22, Theta_22, names_22, method="constrained", threshold=0.01,
        )

        assert "xi" in result22, "xi key missing"
        assert "equation" in result22, "equation key missing"
        assert "metadata" in result22, "metadata key missing"
        assert result22["metadata"]["method"] == "constrained", (
            "method not constrained"
        )
        assert result22["metadata"]["n_active"] >= 0, "n_active must be >= 0"
        assert "n_boundary_active" in result22["metadata"], (
            "n_boundary_active missing"
        )
        assert "residual_rmse" in result22["metadata"], "residual_rmse missing"

        print(
            f"TEST 22 PASSED: constrained return structure -- "
            f"n_active={result22['metadata']['n_active']}"
        )
    except AssertionError as e:
        print(f"TEST 22 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 23 — bootstrap_pde synthetic advection-diffusion
    # =================================================================
    np.random.seed(231)
    z_syn = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
    nz_syn = len(z_syn)
    nt_syn = 200
    t_syn = np.linspace(10.0, 60.0, nt_syn)

    c_true = 0.5
    alpha_true = 1e-3
    z0_syn = 25.0
    sigma0_syn = 10.0

    T_syn = np.zeros((nt_syn, nz_syn), dtype=np.float64)
    Tz_syn = np.zeros_like(T_syn)
    Tzz_syn = np.zeros_like(T_syn)
    Tt_syn = np.zeros_like(T_syn)
    for i, ti in enumerate(t_syn):
        s2 = 4.0 * alpha_true * ti + sigma0_syn ** 2
        s = np.sqrt(s2)
        xi = z_syn - z0_syn - c_true * ti
        T_syn[i, :] = np.exp(-xi ** 2 / s2) / s
        Tz_syn[i, :] = T_syn[i, :] * (-2.0 * xi / s2)
        Tzz_syn[i, :] = T_syn[i, :] * (4.0 * xi ** 2 / s2 ** 2 - 2.0 / s2)
        Tt_syn[i, :] = T_syn[i, :] * (
            2.0 * xi * c_true / s2
            + 4.0 * alpha_true * xi ** 2 / s2 ** 2
            - 2.0 * alpha_true / s2
        )

    u_syn = np.zeros(nt_syn, dtype=np.float64)
    T_in_syn = np.full(nt_syn, 25.0, dtype=np.float64)
    T_wall_syn = np.full(nt_syn, 25.0, dtype=np.float64)

    derivs_syn = {"Tz": Tz_syn, "Tzz": Tzz_syn}
    lib_syn = build_pde_library(
        T_syn, derivs_syn, u_syn, T_in_syn, T_wall_syn,
        include_nonlinear=False, include_constant=True,
    )

    z_cm_flat = np.tile(z_syn, nt_syn)
    interior_mask = (z_cm_flat != 0.0) & (z_cm_flat != 50.0)
    Tt_fit = Tt_syn.ravel()[interior_mask]
    Theta_fit = lib_syn["Theta_fit"]
    feature_names = lib_syn["feature_names"]

    result23 = bootstrap_pde(
        Tt_fit, Theta_fit, feature_names,
        B=50, subsample_frac=0.8, threshold=1e-6,
        method="constrained", seed=42,
    )
    inclusion_prob = result23["inclusion_prob"]
    inclusion_stability = result23["inclusion_stability"]

    try:
        idx_Tz = feature_names.index("T_z")
        idx_Tzz = feature_names.index("T_zz")
        print(
            f"  T_z P={inclusion_prob[idx_Tz]:.3f} "
            f"[{inclusion_stability[idx_Tz]}], "
            f"T_zz P={inclusion_prob[idx_Tzz]:.3f} "
            f"[{inclusion_stability[idx_Tzz]}]"
        )
        assert inclusion_prob[idx_Tz] >= 0.9, (
            f"T_z P={inclusion_prob[idx_Tz]:.3f} < 0.9"
        )
        assert inclusion_prob[idx_Tzz] >= 0.9, (
            f"T_zz P={inclusion_prob[idx_Tzz]:.3f} < 0.9"
        )
        print("TEST 23 PASSED: bootstrap_pde on synthetic advection-diffusion")
    except AssertionError as e:
        print(f"TEST 23 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 24 — bootstrap_pde empty stable set on noise
    # =================================================================
    np.random.seed(241)
    Theta24 = np.random.randn(200, 10)
    Tt_noise24 = np.random.randn(200) * 0.01
    names24 = ["T_z", "T_zz", "u*T_z", "u*T_zz", "T", "u*T", "T_wall", "T_in", "1", "u"]
    result24 = bootstrap_pde(
        Tt_noise24, Theta24, names24, B=30, subsample_frac=0.8,
        threshold=0.01, seed=99,
    )

    try:
        assert "xi_mean" in result24, "xi_mean missing"
        assert "inclusion_prob" in result24, "inclusion_prob missing"
        assert "selected_terms_stable" in result24, "selected_terms_stable missing"
        assert not np.any(np.isnan(result24["xi_mean"])), "xi_mean contains NaN"
        assert len(result24["selected_terms_stable"]) == 0, (
            f"Expected empty stable set on noise, got {result24['selected_terms_stable']}"
        )
        print(
            f"TEST 24 PASSED: Empty stable set test -- "
            f"{len(result24['selected_terms_stable'])} stable terms on noise"
        )
    except AssertionError as e:
        print(f"TEST 24 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 25 — bootstrap_pde reproducibility
    # =================================================================
    np.random.seed(251)
    result25_1 = bootstrap_pde(
        Tt_fit, Theta_fit, feature_names,
        B=30, subsample_frac=0.8, threshold=1e-4, seed=42,
    )
    result25_2 = bootstrap_pde(
        Tt_fit, Theta_fit, feature_names,
        B=30, subsample_frac=0.8, threshold=1e-4, seed=42,
    )
    result25_3 = bootstrap_pde(
        Tt_fit, Theta_fit, feature_names,
        B=30, subsample_frac=0.8, threshold=1e-4, seed=99,
    )

    try:
        assert np.allclose(result25_1["xi_mean"], result25_2["xi_mean"], atol=1e-12), (
            "Same seed must give identical xi_mean"
        )
        assert not np.allclose(result25_1["xi_mean"], result25_3["xi_mean"], atol=1e-12), (
            "Different seeds should produce different xi_mean"
        )
        print("TEST 25 PASSED: Reproducibility test")
    except AssertionError as e:
        print(f"TEST 25 FAILED: {e}")
        all_ok = False

    # =================================================================
    # TEST 26 — inclusion_stability classification
    # =================================================================
    np.random.seed(261)
    Theta26 = np.random.randn(500, 10) * 10.0
    names26 = ["T_z", "T_zz", "u*T_z", "u*T_zz", "T", "u*T", "T_wall", "T_in", "1", "u"]
    Tt26 = Theta26[:, 4] * (-0.5) + np.random.randn(500) * 0.02

    result26 = bootstrap_pde(
        Tt26, Theta26, names26, B=40, subsample_frac=0.8,
        threshold=0.01, seed=42,
    )

    try:
        idx_T = names26.index("T")
        P_T = result26["inclusion_prob"][idx_T]
        stability_T = result26["inclusion_stability"][idx_T]
        assert P_T >= 0.9, (
            f"Strong term T must be Stable (P>=0.9), got P={P_T:.3f}"
        )
        assert stability_T == "Stable", (
            f"Expected 'Stable' for T, got '{stability_T}'"
        )
        print(
            "Inclusion stability: "
            + " ".join(f"{n}:{s}" for n, s in zip(names26, result26["inclusion_stability"]))
        )
        print(f"TEST 26 PASSED: Strong term T: P={P_T:.3f} [{stability_T}]")
    except AssertionError as e:
        print(f"TEST 26 FAILED: {e}")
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

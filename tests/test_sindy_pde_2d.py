"""Tests for 2D Axisymmetric Cylindrical PDE Discovery and Galerkin ROM (src.sindy_pde_2d).

Covers:
  - Cylindrical inner product normalization and orthonormality
  - Regularization at r=0 for radial Laplacian
  - 2D derivative accuracy on analytical fields
  - Sensor interpolation with NaN handling on ALTAYR geometry
  - 2D candidate library construction and boundary masking
  - Sparse PDE discovery with physical sign constraints
  - Cylindrical weighted POD decomposition
  - Galerkin projection tensor assembly
  - Forward stiff ODE simulation & temperature field reconstruction
"""

import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.load_altayr import coords_interior
from src.sindy_pde_2d import (
    build_pde_2d_library,
    compute_cylindrical_derivatives,
    cylindrical_inner_product,
    decompose_pod_cylindrical_2d,
    discover_pde_2d_sparse,
    interpolate_sensors_to_cylindrical_grid,
    project_pde_to_galerkin_ode,
    simulate_galerkin_ode,
)


def test_inner_product_normalization():
    """TEST 1: Cylindrical inner product normalization <1, 1>_V = 1.0."""
    r_grid = np.linspace(0.0, 0.25, 26)
    z_grid = np.linspace(0.0, 0.50, 51)
    f_one = np.ones((len(r_grid), len(z_grid)), dtype=np.float64)

    ip_11 = cylindrical_inner_product(f_one, f_one, r_grid, z_grid)
    assert abs(ip_11 - 1.0) < 1e-12, f"<1, 1>_V = {ip_11:.14f}, expected 1.0"


def test_regularization_at_r_zero_parabolic():
    """TEST 2: Regularization at r=0 on parabolic profile T(r,z) = 1 - (r/R)^2.

    Analytical: Lap_r T = -4 / R^2 everywhere, including r=0.
    """
    R = 0.25
    L = 0.50
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, R, nr)
    z_grid = np.linspace(0.0, L, nz)
    t_grid = np.array([0.0, 1.0])

    R_mesh, _ = np.meshgrid(r_grid, z_grid, indexing="ij")
    T_field = 1.0 - (R_mesh / R) ** 2
    T_3d = np.stack([T_field, T_field], axis=0)

    derivs = compute_cylindrical_derivatives(T_3d, r_grid, z_grid, t_grid, smooth=False)
    Lap_r = derivs["Lap_r"][0]
    expected_lap = -4.0 / (R ** 2)

    # Check at r=0
    lap_r0 = Lap_r[0, :]
    assert np.allclose(lap_r0, expected_lap, rtol=1e-3, atol=1e-3), (
        f"Lap_r at r=0 is {lap_r0[0]}, expected {expected_lap}"
    )
    # Check interior r
    lap_interior = Lap_r[:-1, :]
    assert np.allclose(lap_interior, expected_lap, rtol=1e-2, atol=1e-2), (
        f"Interior Lap_r max error = {np.max(np.abs(lap_interior - expected_lap))}"
    )


def test_cylindrical_pod_orthonormality():
    """TEST 3: Cylindrical POD spatial modes orthonormality <phi_i, phi_j>_V = delta_ij."""
    nr, nz, nt = 26, 51, 80
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 100.0, nt)

    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    T_series = np.zeros((nt, nr, nz), dtype=np.float64)
    for ti, t_val in enumerate(t_grid):
        T_series[ti] = (
            300.0
            + 50.0 * np.exp(-t_val / 50.0) * (1.0 - (R_m / 0.25) ** 2)
            + 30.0 * np.sin(np.pi * Z_m / 0.50) * np.cos(t_val / 20.0)
            + 20.0 * (R_m / 0.25) ** 2 * np.cos(np.pi * Z_m / 0.50) * np.sin(t_val / 15.0)
            + 15.0 * np.sin(2.0 * np.pi * Z_m / 0.50) * np.sin(t_val / 30.0)
        )

    modes, coeffs, S, energy_cum, T_mean = decompose_pod_cylindrical_2d(
        T_series, r_grid, z_grid, n_modes=4
    )

    n_modes = modes.shape[0]
    assert n_modes == 4
    for i in range(n_modes):
        for j in range(n_modes):
            ip = cylindrical_inner_product(modes[i], modes[j], r_grid, z_grid)
            expected = 1.0 if i == j else 0.0
            assert abs(ip - expected) < 1e-6, (
                f"<phi_{i}, phi_{j}>_V = {ip:.8e}, expected {expected}"
            )


def test_2d_derivative_accuracy_analytical():
    """TEST 4: 2D spatial derivative accuracy on analytical field T = (R^2 - r^2)*cos(pi*z/L)."""
    R, L = 0.25, 0.50
    nr, nz = 51, 101
    r_grid = np.linspace(0.0, R, nr)
    z_grid = np.linspace(0.0, L, nz)
    t_grid = np.array([0.0, 1.0])

    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    T_field = (R ** 2 - R_m ** 2) * np.cos(np.pi * Z_m / L)
    T_3d = np.stack([T_field, T_field], axis=0)

    derivs = compute_cylindrical_derivatives(T_3d, r_grid, z_grid, t_grid, smooth=False)

    # Analytical derivatives
    Tz_exact = (R ** 2 - R_m ** 2) * (-np.pi / L) * np.sin(np.pi * Z_m / L)
    Tzz_exact = (R ** 2 - R_m ** 2) * (-(np.pi / L) ** 2) * np.cos(np.pi * Z_m / L)
    Lap_r_exact = -4.0 * np.cos(np.pi * Z_m / L)

    # Interior checks (avoid boundary finite difference stencils)
    Tz_num = derivs["Tz"][0, 1:-1, 1:-1]
    Tz_ref = Tz_exact[1:-1, 1:-1]
    assert np.allclose(Tz_num, Tz_ref, atol=1e-3, rtol=1e-3)

    Tzz_num = derivs["Tzz"][0, 1:-1, 1:-1]
    Tzz_ref = Tzz_exact[1:-1, 1:-1]
    assert np.allclose(Tzz_num, Tzz_ref, atol=1e-2, rtol=1e-2)

    Lapr_num = derivs["Lap_r"][0, :-1, 1:-1]
    Lapr_ref = Lap_r_exact[:-1, 1:-1]
    assert np.allclose(Lapr_num, Lapr_ref, atol=1e-2, rtol=1e-2)


def test_sensor_interpolation_altayr_geometry():
    """TEST 5: Mapping 55 ALTAYR sensors to cylindrical (r, z) grid."""
    nt = 10
    T_sensors = np.full((nt, 55), 350.0, dtype=np.float64)
    # Add radial and axial variation
    r_coords = coords_interior["r_cm"] / 100.0
    z_coords = coords_interior["z_cm"] / 100.0
    for k in range(55):
        T_sensors[:, k] += 50.0 * (1.0 - (r_coords[k] / 0.25) ** 2) - 20.0 * (z_coords[k] / 0.50)

    T_2d, r_grid, z_grid = interpolate_sensors_to_cylindrical_grid(
        T_sensors, coords_interior, nr=26, nz=51
    )

    assert T_2d.shape == (nt, 26, 51)
    assert not np.any(np.isnan(T_2d))
    assert np.all(T_2d > 300.0) and np.all(T_2d < 450.0)


def test_sensor_interpolation_nan_handling():
    """TEST 6: Sensor interpolation handles faulty sensors (NaNs) via nearest/boundary padding."""
    T_sensors = np.full(55, 300.0, dtype=np.float64)
    # Corrupt 10 sensors with NaN
    T_sensors[[0, 5, 11, 12, 20, 25, 35, 45, 50, 54]] = np.nan

    T_2d, r_grid, z_grid = interpolate_sensors_to_cylindrical_grid(
        T_sensors, coords_interior, nr=26, nz=51
    )

    assert T_2d.shape == (26, 51)
    assert not np.any(np.isnan(T_2d))
    assert np.allclose(T_2d, 300.0, atol=1e-6)


def test_pde_2d_library_shapes_and_conditioning():
    """TEST 7: 2D library construction feature names, shapes, and condition number."""
    nr, nz, nt = 26, 51, 30
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 300.0, nt)
    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")

    T_2d = np.zeros((nt, nr, nz), dtype=np.float64)
    for i, t_val in enumerate(t_grid):
        T_2d[i] = (
            300.0
            + 80.0 * (1.0 - (R_m / 0.25) ** 2) * np.exp(-t_val / 200.0)
            - 50.0 * (Z_m / 0.50) * np.cos(t_val / 100.0)
        )

    derivs = compute_cylindrical_derivatives(T_2d, r_grid, z_grid, t_grid)
    u = 500.0 + 50.0 * np.sin(t_grid / 50.0)
    Tin = 400.0 + 30.0 * np.cos(t_grid / 60.0)
    Twall = 300.0 + 20.0 * np.sin(t_grid / 40.0)

    lib = build_pde_2d_library(T_2d, derivs, u, Tin, Twall)
    assert len(lib["feature_names"]) == 16
    assert lib["Theta_fit"].shape[1] == 16
    assert np.isfinite(lib["kappa"])
    assert np.allclose(np.linalg.norm(lib["Theta_fit"], axis=0), 1.0, atol=1e-12)


def test_sparse_2d_pde_discovery_synthetic():
    """TEST 8: Synthetic 2D PDE recovery (dT/dt = alpha*Lap_tot - u*T_z)."""
    nr, nz, nt = 26, 51, 50
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 10.0, nt)

    alpha_true = 2.0e-5
    u_adv_true = -5.0e-4

    # Fabricate library columns
    M = nt * (nr - 2) * (nz - 2)
    names = ["1", "T", "T_z", "u*T_z", "T_zz", "Lap_r", "Lap_tot", "T*T_zz", "T*Lap_r", "T^2", "Tin", "Twall", "u*(Tin-T)", "Twall-T", "T*Twall", "u"]
    n_terms = len(names)

    rng = np.random.RandomState(123)
    Theta_fit = rng.randn(M, n_terms)
    col_norms = np.linalg.norm(Theta_fit, axis=0)
    Theta_norm = Theta_fit / col_norms

    idx_lap = names.index("Lap_tot")
    idx_utz = names.index("u*T_z")

    # True physical RHS
    Tt_phys = alpha_true * Theta_fit[:, idx_lap] + u_adv_true * Theta_fit[:, idx_utz]

    disc = discover_pde_2d_sparse(Theta_norm, Tt_phys, names, threshold=1e-3)
    xi_phys = disc["xi"] / col_norms

    assert abs(xi_phys[idx_lap] - alpha_true) < 1e-6
    assert abs(xi_phys[idx_utz] - u_adv_true) < 1e-6
    assert disc["metadata"]["n_active"] == 2


def test_galerkin_projection_operators_linear_decay():
    """TEST 9: Galerkin projection consistency on 1-mode linear decay PDE (dT/dt = -lambda*T)."""
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)

    # 1 mode
    phi1 = np.ones((1, nr, nz), dtype=np.float64)  # <1, 1>_V = 1.0
    T_mean = np.zeros((nr, nz), dtype=np.float64)

    decay_rate = -0.05
    pde_model = {
        "xi": np.array([decay_rate]),
        "feature_names": ["T"],
    }

    ode_sys = project_pde_to_galerkin_ode(pde_model, phi1, T_mean, r_grid, z_grid)
    L_mat = ode_sys["L"]

    assert L_mat.shape == (1, 1)
    assert abs(L_mat[0, 0] - decay_rate) < 1e-12


def test_galerkin_ode_forward_integration_exponential():
    """TEST 10: Galerkin stiff forward ODE integration matches exponential decay solution."""
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)

    phi1 = np.ones((1, nr, nz), dtype=np.float64)
    T_mean = np.zeros((nr, nz), dtype=np.float64)

    lam = 0.02
    pde_model = {"xi": np.array([-lam]), "feature_names": ["T"]}
    ode_sys = project_pde_to_galerkin_ode(pde_model, phi1, T_mean, r_grid, z_grid)

    t_eval = np.linspace(0.0, 100.0, 101)
    a0 = np.array([50.0])

    sim = simulate_galerkin_ode(
        t_eval, a0, ode_sys,
        u_func=lambda t: 0.0,
        Tin_func=lambda t: 0.0,
        Twall_func=lambda t: 0.0,
        method="Radau",
    )

    assert sim["success"]
    a_exact = a0[0] * np.exp(-lam * t_eval)
    err = np.max(np.abs(sim["a"][:, 0] - a_exact))
    assert err < 1e-4, f"Decay ODE error = {err:.2e}"


def test_galerkin_projection_quadratic_tensor():
    """TEST 11: Galerkin projection correctly populates quadratic tensor Q from T^2."""
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)

    phi = np.ones((2, nr, nz), dtype=np.float64) * (1.0 / np.sqrt(2.0))
    T_mean = np.zeros((nr, nz), dtype=np.float64)

    gamma = 0.001
    pde_model = {"xi": np.array([gamma]), "feature_names": ["T^2"]}
    ode_sys = project_pde_to_galerkin_ode(pde_model, phi, T_mean, r_grid, z_grid)

    Q = ode_sys["Q"]
    assert Q.shape == (2, 2, 2)
    assert np.all(np.abs(Q) > 0.0)


def test_energy_balance_and_stability_constant_boundary():
    """TEST 12: Thermal energy balance and stability with boundary source Twall-T."""
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)

    phi1 = np.ones((1, nr, nz), dtype=np.float64)
    T_mean = np.full((nr, nz), 200.0, dtype=np.float64)

    h_wall = 0.01
    pde_model = {"xi": np.array([h_wall]), "feature_names": ["Twall-T"]}
    ode_sys = project_pde_to_galerkin_ode(pde_model, phi1, T_mean, r_grid, z_grid)

    t_eval = np.linspace(0.0, 500.0, 200)
    a0 = np.array([100.0])  # Initial T = 300 deg C
    T_wall_const = 200.0

    sim = simulate_galerkin_ode(
        t_eval, a0, ode_sys,
        u_func=lambda t: 0.0,
        Tin_func=lambda t: 0.0,
        Twall_func=lambda t: T_wall_const,
        method="Radau",
    )

    assert sim["success"]
    # Should relax towards a = 0 (so T -> T_mean = 200 deg C)
    final_a = sim["a"][-1, 0]
    assert abs(final_a) < 1.0, f"Final modal amplitude = {final_a}, expected decay to 0"


def test_bdf_vs_radau_galerkin_solver():
    """TEST 13: Comparison of stiff solvers (BDF vs Radau) on multi-mode Galerkin ROM."""
    nr, nz = 26, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)

    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    phi1 = np.ones((nr, nz), dtype=np.float64)
    phi2 = np.sqrt(2.0) * (1.0 - (R_m / 0.25) ** 2)
    # Orthogonalize phi2 against phi1
    ip12 = cylindrical_inner_product(phi1, phi2, r_grid, z_grid)
    phi2 -= ip12 * phi1
    phi2 /= np.sqrt(cylindrical_inner_product(phi2, phi2, r_grid, z_grid))
    modes = np.stack([phi1, phi2], axis=0)

    T_mean = np.full((nr, nz), 250.0)
    pde_model = {
        "xi": np.array([-0.01, 1.0e-5]),
        "feature_names": ["T", "Lap_tot"],
    }
    ode_sys = project_pde_to_galerkin_ode(pde_model, modes, T_mean, r_grid, z_grid)

    t_eval = np.linspace(0.0, 50.0, 51)
    a0 = np.array([30.0, 15.0])

    sim_radau = simulate_galerkin_ode(
        t_eval, a0, ode_sys,
        u_func=lambda t: 10.0,
        Tin_func=lambda t: 250.0,
        Twall_func=lambda t: 250.0,
        method="Radau",
    )
    sim_bdf = simulate_galerkin_ode(
        t_eval, a0, ode_sys,
        u_func=lambda t: 10.0,
        Tin_func=lambda t: 250.0,
        Twall_func=lambda t: 250.0,
        method="BDF",
    )

    assert sim_radau["success"] and sim_bdf["success"]
    diff = np.max(np.abs(sim_radau["a"] - sim_bdf["a"]))
    assert diff < 1e-3, f"Radau vs BDF maximum difference = {diff:.2e}"


def test_dimensional_and_physical_bounds():
    """TEST 14: Default physical sign bounds conform to second law and advection direction."""
    from src.sindy_pde_2d import _get_default_2d_bounds

    names = ["1", "T", "T_z", "u*T_z", "T_zz", "Lap_r", "Lap_tot", "T*T_zz", "T*Lap_r", "T^2", "Tin", "Twall", "u*(Tin-T)", "Twall-T", "T*Twall", "u"]
    lb, ub = _get_default_2d_bounds(names)

    # u*T_z must be <= 0
    assert ub[names.index("u*T_z")] == 0.0
    # Lap_tot, Lap_r, T_zz must be >= 0
    assert lb[names.index("Lap_tot")] == 0.0
    assert lb[names.index("Lap_r")] == 0.0
    assert lb[names.index("T_zz")] == 0.0
    # Tin, Twall must be >= 0
    assert lb[names.index("Tin")] == 0.0
    assert lb[names.index("Twall")] == 0.0


def test_full_2d_reconstruction_fidelity():
    """TEST 15: Full 2D temperature field reconstruction matches POD projection."""
    nr, nz, nt = 26, 51, 20
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 50.0, nt)

    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    T_series = np.zeros((nt, nr, nz))
    for i, t_val in enumerate(t_grid):
        T_series[i] = 300.0 + 40.0 * np.exp(-t_val / 20.0) * (1.0 - (R_m / 0.25) ** 2)

    modes, coeffs, S, energy_cum, T_mean = decompose_pod_cylindrical_2d(
        T_series, r_grid, z_grid, n_modes=3
    )

    # Reconstruct at t=0
    T_rec_0 = T_mean + np.sum(coeffs[0, :, np.newaxis, np.newaxis] * modes, axis=0)
    rmse_0 = np.sqrt(np.mean((T_series[0] - T_rec_0) ** 2))
    assert rmse_0 < 1.0, f"POD initial reconstruction RMSE = {rmse_0:.2f} K"


def run_tests() -> bool:
    """Run all 2D PDE-SINDy and Galerkin tests. Returns True if all pass."""
    tests = [
        test_inner_product_normalization,
        test_regularization_at_r_zero_parabolic,
        test_cylindrical_pod_orthonormality,
        test_2d_derivative_accuracy_analytical,
        test_sensor_interpolation_altayr_geometry,
        test_sensor_interpolation_nan_handling,
        test_pde_2d_library_shapes_and_conditioning,
        test_sparse_2d_pde_discovery_synthetic,
        test_galerkin_projection_operators_linear_decay,
        test_galerkin_ode_forward_integration_exponential,
        test_galerkin_projection_quadratic_tensor,
        test_energy_balance_and_stability_constant_boundary,
        test_bdf_vs_radau_galerkin_solver,
        test_dimensional_and_physical_bounds,
        test_full_2d_reconstruction_fidelity,
    ]

    all_passed = True
    print("\n=======================================================")
    print("RUNNING 2D CYLINDRICAL PDE-SINDy & GALERKIN TEST SUITE")
    print("=======================================================")
    for t in tests:
        try:
            t()
            print(f"[PASS] {t.__name__}")
        except Exception as e:
            print(f"[FAIL] {t.__name__}: {e}")
            all_passed = False

    print("=======================================================")
    if all_passed:
        print(f"ALL {len(tests)} TESTS PASSED SUCCESSFULLY!")
    else:
        print("SOME TESTS FAILED.")
    print("=======================================================\n")
    return all_passed


if __name__ == "__main__":
    ok = run_tests()
    raise SystemExit(0 if ok else 1)

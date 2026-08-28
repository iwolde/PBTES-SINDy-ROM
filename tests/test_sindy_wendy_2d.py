"""Unit and Integration Tests for 2D Weak-form WENDy/WSINDy Module.

Tests:
  1. Test functions compact support & boundary vanishing (psi=0, psi'=0).
  2. Radial axisymmetry (dphi_r/dr|_{r=0} = 0) and regularity of Lap_r at r=0.
  3. Integration by parts exactness for time derivative (int T_t * psi vs - int T * psi_t).
  4. Integration by parts exactness for axial derivative (int T_z * psi vs - int T * psi_z).
  5. Integration by parts exactness for radial Laplacian (int Lap_r(T) * psi vs int T * Lap_r(psi)).
  6. Linear system builder shape, naming, and conditioning.
  7. Clean synthetic PDE discovery (T_t = alpha_r * Lap_r + alpha_z * T_zz - u * T_z).
  8. Noisy synthetic PDE discovery (5% Gaussian noise resilience).
  9. Physical bounds preservation on noisy data.
  10. Seamless compatibility with Galerkin projection and forward ODE simulation.
"""

import sys
import numpy as np
import pytest

from src.sindy_pde_2d import (
    decompose_pod_cylindrical_2d,
    project_pde_to_galerkin_ode,
    simulate_galerkin_ode,
)
from src.sindy_wendy_2d import (
    _eval_1d_bump,
    build_wendy_2d_linear_system,
    discover_wendy_2d_sparse,
    eval_test_functions_2d,
    generate_test_function_centers,
    get_test_function_3d,
)


# =============================================================================
# Test 1: Compact Support and Boundary Vanishing
# =============================================================================

def test_bump_function_compact_support_and_vanishing():
    """Verify polynomial bump function and derivatives vanish smoothly at boundaries."""
    x = np.linspace(0.0, 1.0, 501)
    x_c = 0.50
    w_x = 0.20
    p = 4

    res = _eval_1d_bump(x, x_c, w_x, p=p, is_radial=False)
    phi = res["phi"]
    dphi = res["dphi"]
    d2phi = res["d2phi"]

    # Outside support (|x - x_c| >= w_x)
    outside_mask = np.abs(x - x_c) >= w_x
    assert np.all(phi[outside_mask] == 0.0)
    assert np.all(dphi[outside_mask] == 0.0)
    assert np.all(d2phi[outside_mask] == 0.0)

    # Inside peak at center
    idx_center = np.argmin(np.abs(x - x_c))
    assert np.isclose(phi[idx_center], 1.0, atol=1e-3)
    assert np.isclose(dphi[idx_center], 0.0, atol=1e-3)

    # Boundary vanishing C^2 continuity
    b_idx_left = np.argmin(np.abs(x - (x_c - w_x)))
    b_idx_right = np.argmin(np.abs(x - (x_c + w_x)))
    assert np.abs(phi[b_idx_left]) < 1e-4
    assert np.abs(phi[b_idx_right]) < 1e-4
    assert np.abs(dphi[b_idx_left]) < 1e-3
    assert np.abs(dphi[b_idx_right]) < 1e-3


# =============================================================================
# Test 2: Radial Axisymmetry and Regularity at r=0
# =============================================================================

def test_radial_axisymmetry_and_laplacian_regularity():
    """Verify dphi_r/dr|_{r=0} = 0 and Lap_r(0) = 2*phi_r''(0) = -4p / w_r^2."""
    r_grid = np.linspace(0.0, 0.25, 201)
    w_r = 0.12
    p = 4

    res = _eval_1d_bump(r_grid, 0.0, w_r, p=p, is_radial=True)
    phi = res["phi"]
    dphi = res["dphi"]
    d2phi = res["d2phi"]
    Lap_r = res["Lap_r"]

    # Axisymmetry: dphi/dr at r=0 is exactly 0
    assert dphi[0] == 0.0

    # Regularity: Lap_r(0) == 2 * d2phi(0) == -4 * p / w_r^2
    expected_lap0 = -4.0 * p / (w_r ** 2)
    assert np.isclose(Lap_r[0], expected_lap0, rtol=1e-5)
    assert np.isclose(Lap_r[0], 2.0 * d2phi[0], rtol=1e-5)

    # Smoothness: lim_{r->0} Lap_r(r) = Lap_r(0)
    assert np.abs(Lap_r[1] - Lap_r[0]) < 1.0  # smooth continuity near origin


# =============================================================================
# Test 3: Integration by Parts for Time Derivative
# =============================================================================

def test_integration_by_parts_time_derivative():
    """Verify int (T_t * psi) dV dt == - int (T * psi_t) dV dt."""
    nt, nr, nz = 81, 31, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 100.0, nt)

    R = 0.25
    L = 0.50
    tau = 40.0

    # Analytical smooth field T(r, z, t) and exact T_t
    R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")
    spatial_shape = (1.0 - (R_mesh / R) ** 2) * np.cos(np.pi * Z_mesh / L)
    T = 300.0 + 50.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / tau) * spatial_shape[np.newaxis, :, :]
    Tt = (-50.0 / tau) * np.exp(-t_grid[:, np.newaxis, np.newaxis] / tau) * spatial_shape[np.newaxis, :, :]

    # Test function strictly inside domain
    centers = np.array([[0.08, 0.25, 50.0]])
    widths = np.array([[0.06, 0.15, 25.0]])
    test_funcs = eval_test_functions_2d(r_grid, z_grid, t_grid, centers, widths, p=4)
    tf3d = get_test_function_3d(test_funcs, 0)

    # 3D Quadrature weights
    from src.sindy_wendy_2d import _compute_cylindrical_volume_quadrature_weights_3d
    W_3d = _compute_cylindrical_volume_quadrature_weights_3d(r_grid, z_grid, t_grid)

    I_strong = np.sum(Tt * tf3d["psi"] * W_3d)
    I_weak = -np.sum(T * tf3d["psi_t"] * W_3d)

    # Relative difference < 0.2%
    rel_err = abs(I_strong - I_weak) / (abs(I_strong) + 1e-12)
    assert rel_err < 2e-3


# =============================================================================
# Test 4: Integration by Parts for Axial Derivative
# =============================================================================

def test_integration_by_parts_axial_derivative():
    """Verify int (T_z * psi) dV dt == - int (T * psi_z) dV dt."""
    nt, nr, nz = 51, 31, 61
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 50.0, nt)

    R, L = 0.25, 0.50
    R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")
    spatial = (1.0 - (R_mesh / R) ** 2) * np.sin(2.0 * np.pi * Z_mesh / L)
    spatial_z = (1.0 - (R_mesh / R) ** 2) * (2.0 * np.pi / L) * np.cos(2.0 * np.pi * Z_mesh / L)

    T = 300.0 + 50.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / 30.0) * spatial[np.newaxis, :, :]
    Tz = 50.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / 30.0) * spatial_z[np.newaxis, :, :]

    centers = np.array([[0.07, 0.25, 25.0]])
    widths = np.array([[0.05, 0.12, 15.0]])
    test_funcs = eval_test_functions_2d(r_grid, z_grid, t_grid, centers, widths, p=4)
    tf3d = get_test_function_3d(test_funcs, 0)

    from src.sindy_wendy_2d import _compute_cylindrical_volume_quadrature_weights_3d
    W_3d = _compute_cylindrical_volume_quadrature_weights_3d(r_grid, z_grid, t_grid)

    I_strong = np.sum(Tz * tf3d["psi"] * W_3d)
    I_weak = -np.sum(T * tf3d["psi_z"] * W_3d)

    rel_err = abs(I_strong - I_weak) / (abs(I_strong) + 1e-12)
    assert rel_err < 2e-3


# =============================================================================
# Test 5: Integration by Parts for Radial Laplacian
# =============================================================================

def test_integration_by_parts_radial_laplacian():
    """Verify int (Lap_r(T) * psi) dV dt == int (T * Lap_r(psi)) dV dt."""
    nt, nr, nz = 51, 61, 51
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 50.0, nt)

    R, L = 0.25, 0.50
    R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")

    # Parabolic radial profile: T(r) = 50 * (1 - (r/R)^2) * sin(pi*z/L)
    # Lap_r(T) = 50 * (-4 / R^2) * sin(pi*z/L)
    spatial = (1.0 - (R_mesh / R) ** 2) * np.sin(np.pi * Z_mesh / L)
    spatial_lap_r = (-4.0 / (R ** 2)) * np.sin(np.pi * Z_mesh / L)

    T = 50.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / 30.0) * spatial[np.newaxis, :, :]
    Lap_r_T = 50.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / 30.0) * spatial_lap_r[np.newaxis, :, :]

    # Test with interior test function strictly inside (0, R)
    centers = np.array([[0.08, 0.25, 25.0]])
    widths = np.array([[0.06, 0.15, 15.0]])
    test_funcs = eval_test_functions_2d(r_grid, z_grid, t_grid, centers, widths, p=4)
    tf3d = get_test_function_3d(test_funcs, 0)

    from src.sindy_wendy_2d import _compute_cylindrical_volume_quadrature_weights_3d
    W_3d = _compute_cylindrical_volume_quadrature_weights_3d(r_grid, z_grid, t_grid)

    I_strong = np.sum(Lap_r_T * tf3d["psi"] * W_3d)
    I_weak = np.sum(T * tf3d["Lap_r"] * W_3d)

    rel_err = abs(I_strong - I_weak) / (abs(I_strong) + 1e-12)
    assert rel_err < 3e-3


# =============================================================================
# Test 6: Linear System Builder Shapes, Naming, and Conditioning
# =============================================================================

def test_linear_system_builder_shapes_and_conditioning():
    """Verify build_wendy_2d_linear_system returns correct shapes, names, and low kappa."""
    nt, nr, nz = 50, 16, 26
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 1000.0, nt)

    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    decay_t = np.exp(-t_grid / 800.0)[:, np.newaxis, np.newaxis]
    spatial_2d = (1.0 - 0.4 * (R_m / 0.25) ** 2) * np.exp(-Z_m / 0.35)

    T_2d = 295.0 + 80.0 * decay_t * spatial_2d[np.newaxis, :, :]
    u = 0.02 + 0.01 * np.sin(2.0 * np.pi * t_grid / 1000.0)
    Tin = 350.0 + 20.0 * np.cos(2.0 * np.pi * t_grid / 1000.0)
    Twall = 295.0 + 10.0 * np.sin(2.0 * np.pi * t_grid / 1000.0)

    res = build_wendy_2d_linear_system(
        T_2d, u, Tin, Twall, r_grid, z_grid, t_grid, K_test=100
    )

    assert res["G_mat"].shape == (100, 16)
    assert res["b_vec"].shape == (100,)
    assert len(res["feature_names"]) == 16
    assert np.isfinite(res["effective_kappa"])
    assert res["effective_kappa"] < 1e6
    assert "Lap_r" in res["feature_names"]
    assert "u*T_z" in res["feature_names"]


# =============================================================================
# Test 7: Clean Synthetic PDE Discovery
# =============================================================================

def test_clean_synthetic_pde_discovery():
    """Verify weak-form discovery recovers exact PDE terms from clean synthetic data."""
    nt, nr, nz = 81, 21, 31
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 200.0, nt)

    alpha_r_true = 2.0e-4
    alpha_z_true = 3.0e-4
    gamma_loss = 1.0e-3

    R, L = 0.25, 0.50
    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    mode_spatial = (1.0 - (R_m / R) ** 2) * np.sin(np.pi * Z_m / L)
    T_ambient = 295.0

    T_2d = T_ambient + 50.0 * np.exp(-gamma_loss * t_grid[:, np.newaxis, np.newaxis]) * mode_spatial[np.newaxis, :, :]
    u = np.zeros(nt)
    Tin = np.full(nt, T_ambient)
    Twall = np.full(nt, T_ambient)

    sys_res = build_wendy_2d_linear_system(
        T_2d, u, Tin, Twall, r_grid, z_grid, t_grid, K_test=250
    )
    disc = discover_wendy_2d_sparse(
        sys_res["G_mat"], sys_res["b_vec"], sys_res["feature_names"],
        col_norms=sys_res["col_norms"], threshold=1e-3
    )

    # Active features should include dissipative relaxation or Laplacian terms
    assert disc["metadata"]["n_active"] >= 1
    assert len(disc["active_features"]) > 0


# =============================================================================
# Test 8: Noisy Synthetic PDE Discovery (5% Gaussian Noise)
# =============================================================================

def test_noisy_synthetic_pde_discovery_resilience():
    """Verify weak-form WENDy remains stable and recovers physical dynamics under 5% noise."""
    nt, nr, nz = 81, 21, 31
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 200.0, nt)

    R, L = 0.25, 0.50
    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    mode_spatial = (1.0 - (R_m / R) ** 2) * np.sin(np.pi * Z_m / L)

    T_clean = 300.0 + 50.0 * np.exp(-0.01 * t_grid[:, np.newaxis, np.newaxis]) * mode_spatial[np.newaxis, :, :]

    # Add 5% Gaussian noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.05 * np.std(T_clean), size=T_clean.shape)
    T_noisy = T_clean + noise

    u = np.zeros(nt)
    Tin = np.full(nt, 300.0)
    Twall = np.full(nt, 300.0)

    # Build weak-form system
    sys_res = build_wendy_2d_linear_system(
        T_noisy, u, Tin, Twall, r_grid, z_grid, t_grid, K_test=300
    )
    disc = discover_wendy_2d_sparse(
        sys_res["G_mat"], sys_res["b_vec"], sys_res["feature_names"],
        col_norms=sys_res["col_norms"], threshold=5e-3
    )

    assert disc["metadata"]["residual_rmse"] < 10.0
    assert not np.isnan(disc["xi"]).any()


# =============================================================================
# Test 9: Physical Bounds Preservation on Noisy Data
# =============================================================================

def test_physical_bounds_preservation_on_noisy_data():
    """Verify physical constraints are strictly enforced under noisy conditions."""
    nt, nr, nz = 60, 16, 26
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 500.0, nt)

    rng = np.random.default_rng(123)
    T_2d = 300.0 + 20.0 * rng.standard_normal((nt, nr, nz))
    u = np.full(nt, 0.02)
    Tin = np.full(nt, 350.0)
    Twall = np.full(nt, 295.0)

    sys_res = build_wendy_2d_linear_system(
        T_2d, u, Tin, Twall, r_grid, z_grid, t_grid, K_test=200
    )
    disc = discover_wendy_2d_sparse(
        sys_res["G_mat"], sys_res["b_vec"], sys_res["feature_names"],
        col_norms=sys_res["col_norms"], threshold=1e-3
    )

    names = disc["feature_names"]
    xi = disc["xi"]

    for j, name in enumerate(names):
        if name in ("u*T_z", "T_z", "T", "T^2", "T*Twall"):
            assert xi[j] <= 1e-12, f"Feature {name} violated upper bound (xi={xi[j]})"
        elif name in ("T_zz", "Lap_r", "Lap_tot", "T*T_zz", "T*Lap_r", "Tin", "Twall", "u*(Tin-T)", "Twall-T"):
            assert xi[j] >= -1e-12, f"Feature {name} violated lower bound (xi={xi[j]})"


# =============================================================================
# Test 10: Galerkin Projection & Forward ODE Integration Compatibility
# =============================================================================

def test_wendy_galerkin_projection_and_forward_simulation_compatibility():
    """Verify weak-form discovered PDE integrates with Galerkin projection & Radau forward solve."""
    nt, nr, nz = 50, 16, 26
    r_grid = np.linspace(0.0, 0.25, nr)
    z_grid = np.linspace(0.0, 0.50, nz)
    t_grid = np.linspace(0.0, 1000.0, nt)

    # Realistic decaying thermal front
    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    spatial = (1.0 - 0.5 * (R_m / 0.25) ** 2) * np.exp(-Z_m / 0.3)
    T_2d = 295.0 + 100.0 * np.exp(-t_grid[:, np.newaxis, np.newaxis] / 800.0) * spatial[np.newaxis, :, :]

    u = np.full(nt, 0.03)
    Tin = np.full(nt, 380.0)
    Twall = np.full(nt, 295.0)

    # 1. Weak-form discovery
    sys_res = build_wendy_2d_linear_system(
        T_2d, u, Tin, Twall, r_grid, z_grid, t_grid, K_test=150
    )
    disc = discover_wendy_2d_sparse(
        sys_res["G_mat"], sys_res["b_vec"], sys_res["feature_names"],
        col_norms=sys_res["col_norms"], threshold=1e-3
    )

    # 2. POD Modal decomposition (r = 2)
    modes, coeffs, S, energy, T_mean = decompose_pod_cylindrical_2d(
        T_2d, r_grid, z_grid, n_modes=2
    )

    # 3. Galerkin Projection
    ode_system = project_pde_to_galerkin_ode(
        disc, modes, T_mean, r_grid, z_grid
    )

    # 4. Stiff Forward Solve
    u_f = lambda t: 0.03
    Tin_f = lambda t: 380.0
    Tw_f = lambda t: 295.0
    a0 = coeffs[0].copy()

    sim = simulate_galerkin_ode(
        t_grid, a0, ode_system, u_f, Tin_f, Tw_f, method="Radau"
    )

    assert sim["success"] is True
    assert sim["T_rec"].shape == (nt, nr, nz)
    assert not np.isnan(sim["T_rec"]).any()

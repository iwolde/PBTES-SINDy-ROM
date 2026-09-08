"""Unit tests for cylindrical weighted POD, Fourier analysis & symmetry augmentation.

Covers:
  - 3D sensor Voronoi volumetric weight closure (|sum(W) - V_tank| < 1e-10 m^3)
  - 2D radial-axial volume quadrature weight closure (|sum(W_2D) - V_tank| < 1e-10 m^3)
  - Diametral extended weight closure (|sum(W_ext) - V_tank| < 1e-10 m^3)
  - Modal Hilbert orthonormality under volume metric (max |Phi^T W Phi - I| < 1e-10)
  - Centerline Neumann parity (|d_r phi(0, z)| < 1e-6)
  - Discrete azimuthal Fourier projection exactness on synthetic harmonics (m=0, 1, 2)
  - Sensor temperature NaN cleaning and temporal interpolation
  - Pipeline execution and artifact integrity (.npz and .md)

# @verified: physics-consistent
"""

import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.sindy_cylindrical_pod import (
    BED_HEIGHT_M,
    TANK_RADIUS_M,
    V_TANK_M3,
    augment_diametral_symmetry,
    clean_sensor_temperatures,
    compute_cylindrical_quadrature_weights_2d,
    compute_extended_diametral_weights_2d,
    compute_sensor_voronoi_volumes_3d,
    decompose_azimuthal_fourier,
    extract_cylindrical_weighted_pod,
    get_sensor_3d_coordinates,
    run_cylindrical_pod_pipeline,
    save_pipeline_artifacts,
    verify_centerline_parity,
)


def test_sensor_3d_coordinates_structure():
    """Verify coordinate arrays for all 105 thermocouples."""
    coords = get_sensor_3d_coordinates()
    assert len(coords["r_m"]) == 105
    assert len(coords["z_m"]) == 105
    assert len(coords["theta_rad"]) == 105
    assert len(coords["sector_idx"]) == 105
    assert np.all(coords["r_m"] >= 0.0)
    assert np.all(coords["r_m"] <= TANK_RADIUS_M + 1e-4)
    assert np.all(coords["z_m"] >= 0.0)
    assert np.all(coords["z_m"] <= BED_HEIGHT_M + 1e-4)
    assert np.sum(coords["is_surface"]) == 50
    assert np.sum(~coords["is_surface"]) == 55


def test_volumetric_weight_closure_3d_sensors():
    """Check 3D Voronoi cell volumes sum to V_tank within 1e-10 m^3."""
    W_sensors = compute_sensor_voronoi_volumes_3d()
    assert len(W_sensors) == 105
    assert np.all(W_sensors > 0.0), "All sensor Voronoi weights must be positive"
    closure_err = abs(np.sum(W_sensors) - V_TANK_M3)
    assert closure_err < 1e-10, (
        f"3D sensor volume closure error {closure_err:.3e} exceeds 1e-10 m^3"
    )


def test_volumetric_weight_closure_2d_quadrature():
    """Check 2D radial-axial volume weights sum to V_tank within 1e-10 m^3."""
    for nr, nz in [(26, 51), (15, 31), (30, 60)]:
        r_grid = np.linspace(0.0, TANK_RADIUS_M, nr)
        z_grid = np.linspace(0.0, BED_HEIGHT_M, nz)
        W_2d = compute_cylindrical_quadrature_weights_2d(r_grid, z_grid)
        assert np.all(W_2d > 0.0), "All 2D quadrature weights must be strictly positive"
        closure_err = abs(np.sum(W_2d) - V_TANK_M3)
        assert closure_err < 1e-10, (
            f"2D volume closure error {closure_err:.3e} exceeds 1e-10 m^3 for grid ({nr}, {nz})"
        )


def test_volumetric_weight_closure_extended_diametral():
    """Check extended diametral mesh weights sum to V_tank within 1e-10 m^3."""
    r_half = np.linspace(0.0, TANK_RADIUS_M, 26)
    r_ext = np.concatenate([-r_half[:0:-1], r_half])
    z_grid = np.linspace(0.0, BED_HEIGHT_M, 51)
    W_ext = compute_extended_diametral_weights_2d(r_ext, z_grid)
    assert np.all(W_ext > 0.0), "All extended diametral weights must be positive"
    closure_err = abs(np.sum(W_ext) - V_TANK_M3)
    assert closure_err < 1e-10, (
        f"Extended volume closure error {closure_err:.3e} exceeds 1e-10 m^3"
    )


def test_modal_hilbert_orthonormality():
    """Verify discrete Hilbert orthonormality: max |Phi^T W Phi - I| < 1e-10."""
    nr, nz, nt, r_modes = 26, 51, 80, 5
    r_grid = np.linspace(0.0, TANK_RADIUS_M, nr)
    z_grid = np.linspace(0.0, BED_HEIGHT_M, nz)
    W_2d = compute_cylindrical_quadrature_weights_2d(r_grid, z_grid)
    w_flat = W_2d.ravel()

    np.random.seed(42)
    X_snap = np.random.randn(nt, nr * nz)
    Phi, coeffs, S, energy_cum = extract_cylindrical_weighted_pod(
        X_snap, w_flat, n_modes=r_modes
    )

    ortho_matrix = Phi.T @ np.diag(w_flat) @ Phi
    ortho_err = float(np.max(np.abs(ortho_matrix - np.eye(r_modes))))
    assert ortho_err < 1e-10, (
        f"Modal orthonormality residual {ortho_err:.3e} exceeds 1e-10"
    )
    assert len(S) == r_modes
    assert len(energy_cum) == r_modes
    assert np.all(np.diff(energy_cum) >= 0.0)


def test_centerline_parity_and_symmetry():
    """Verify centerline Neumann boundary condition |d_r phi_j(0, z)| < 1e-6."""
    nr, nz, nt, r_modes = 26, 51, 60, 4
    r_grid = np.linspace(0.0, TANK_RADIUS_M, nr)
    z_grid = np.linspace(0.0, BED_HEIGHT_M, nz)

    # Synthetic axisymmetric field
    R_m, Z_m = np.meshgrid(r_grid, z_grid, indexing="ij")
    T_axisym = np.zeros((nt, nr, nz), dtype=np.float64)
    for t_idx in range(nt):
        T_axisym[t_idx] = (
            300.0
            + 50.0 * np.exp(-t_idx / 20.0) * (1.0 - (R_m / TANK_RADIUS_M) ** 2)
            + 20.0 * np.cos(np.pi * Z_m / BED_HEIGHT_M)
        )

    r_ext, T_ext, W_ext = augment_diametral_symmetry(T_axisym, r_grid, z_grid)
    n_ext = len(r_ext)
    Phi_ext, _, _, _ = extract_cylindrical_weighted_pod(
        T_ext.reshape(nt, -1), W_ext.ravel(), n_modes=r_modes
    )
    modes_ext = Phi_ext.T.reshape(r_modes, n_ext, nz)

    max_d_phi_r0 = verify_centerline_parity(modes_ext, r_ext)
    assert max_d_phi_r0 < 1e-6, (
        f"Centerline radial derivative {max_d_phi_r0:.3e} exceeds 1e-6"
    )


def test_azimuthal_fourier_exactness_synthetic():
    """Verify exact modal recovery on synthetic harmonic fields (m=0, 1, 2)."""
    nr, nz, nt = 10, 20, 15
    r_grid = np.linspace(0.0, TANK_RADIUS_M, nr)
    z_grid = np.linspace(0.0, BED_HEIGHT_M, nz)
    W_2d = compute_cylindrical_quadrature_weights_2d(r_grid, z_grid)
    theta = np.arange(5) * 2.0 * np.pi / 5.0

    # 1. Pure m=0
    T_sec_0 = np.ones((5, nt, nr, nz), dtype=np.float64) * 350.0
    res_0 = decompose_azimuthal_fourier(T_sec_0, W_2d)
    assert abs(res_0["eta_0"] - 1.0) < 1e-6
    assert res_0["eta_1"] < 1e-6
    assert res_0["eta_2"] < 1e-6
    assert res_0["is_axisymmetric"] is True

    # 2. Pure m=1
    T_sec_1 = np.cos(theta)[:, None, None, None] * np.ones((1, nt, nr, nz))
    res_1 = decompose_azimuthal_fourier(T_sec_1, W_2d)
    assert res_1["eta_0"] < 1e-6
    assert abs(res_1["eta_1"] - 1.0) < 1e-6
    assert res_1["eta_2"] < 1e-6

    # 3. Pure m=2
    T_sec_2 = np.sin(2.0 * theta)[:, None, None, None] * np.ones((1, nt, nr, nz))
    res_2 = decompose_azimuthal_fourier(T_sec_2, W_2d)
    assert res_2["eta_0"] < 1e-6
    assert res_2["eta_1"] < 1e-6
    assert abs(res_2["eta_2"] - 1.0) < 1e-6


def test_clean_sensor_temperatures():
    """Verify NaN cleaning and temporal interpolation."""
    nt = 50
    T_int = np.ones((nt, 55), dtype=np.float64) * 300.0
    T_surf = np.ones((nt, 50), dtype=np.float64) * 280.0
    T_int[10:15, 2] = np.nan
    T_surf[20:25, 4] = np.nan

    T_i_cl, T_s_cl = clean_sensor_temperatures(T_int, T_surf)
    assert not np.any(np.isnan(T_i_cl))
    assert not np.any(np.isnan(T_s_cl))
    assert np.allclose(T_i_cl[:, 2], 300.0)
    assert np.allclose(T_s_cl[:, 4], 280.0)


def test_pipeline_execution_and_artifacts(tmp_path):
    """Verify full pipeline run and disk artifact generation."""
    dataset_path = os.path.join(
        PROJECT_ROOT,
        "Ensayos ALTAYR Colab Chile",
        "Ensayos con relleno",
        "20260514-102739-.txt",
    )
    if not os.path.exists(dataset_path):
        pytest.skip(f"Dataset not found at {dataset_path}")

    npz_test = str(tmp_path / "test_modes.npz")
    report_test = str(tmp_path / "test_report.md")

    # Fast run with subsample=200 for unit test
    results = run_cylindrical_pod_pipeline(
        dataset_path, subsample=200, nr=15, nz=25, n_modes=3
    )
    save_pipeline_artifacts(results, npz_test, report_test)

    assert os.path.isfile(npz_test)
    assert os.path.isfile(report_test)

    # Verify npz archive keys
    with np.load(npz_test) as data:
        assert "pod_modes" in data
        assert "pod_coeffs" in data
        assert "singular_values" in data
        assert "energy_cum" in data
        assert "W_2d" in data
        assert "W_3d_sensors" in data
        assert data["singular_values"].shape == (3,)

    # Verify quality metrics
    assert results["volume_closure_error_3d"] < 1e-10
    assert results["volume_closure_error_2d"] < 1e-10
    assert results["modal_orthonormality_residual"] < 1e-10
    assert results["centerline_parity_residual"] < 1e-6

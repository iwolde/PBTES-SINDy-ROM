"""Unit tests for continuous cylindrical Galerkin ROM operators & stability audit.

Covers:
  - Centerline L'Hopital limit on synthetic Gaussian and polynomial radial profiles
  - Spatial derivative consistency, boundary parity, and coordinate dimensions
  - Operator dimensions and shapes across truncation ranks r in [1, 2, 3, 5]
  - Asymptotic dissipativity: max Re(lambda(L)) < 0 across all ranks
  - Forced spectrum stability: max Re(lambda(L + u*A)) < 0 across operational flows
  - Monotonic autonomous unforced forward decay under L
  - Full pipeline execution, artifact creation (.npz and .md), and schema validation

# @verified: physics-consistent
"""

from typing import Any
import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.sindy_cylindrical_galerkin import (
    DEFAULT_WENDY_2D_COEFFICIENTS,
    audit_operator_stability,
    compute_cylindrical_derivatives,
    compute_cylindrical_laplacian_r,
    compute_galerkin_operators,
    compute_spatial_derivatives_2d,
    run_galerkin_pipeline,
    simulate_galerkin_ode,
)


@pytest.fixture(scope="module")
def pod_artifacts() -> dict[str, Any]:
    """Load precomputed Phase A-Sym 1 cylindrical POD artifacts."""
    npz_path = os.path.join(PROJECT_ROOT, "output", "data", "cylindrical_pod_modes.npz")
    if not os.path.exists(npz_path):
        pytest.skip(f"Required artifact {npz_path} does not exist.")
    with np.load(npz_path) as data:
        return {
            "pod_modes": data["pod_modes"],
            "T_mean_2d": data["T_mean_2d"],
            "r_grid": data["r_grid"],
            "z_grid": data["z_grid"],
            "W_2d": data["W_2d"],
        }


def test_centerline_lhopital_limit_synthetic():
    """Verify analytical L'Hopital limit Lap_r(f)(0, z) == 2 * d^2 f / dr^2 (0, z)."""
    nr = 26
    nz = 51
    r_grid = np.linspace(0.0, 0.25, nr, dtype=np.float64)
    z_grid = np.linspace(0.0, 0.50, nz, dtype=np.float64)
    R_mesh, Z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")

    # Profile 1: Parabolic polynomial f(r, z) = (1 - 4 r^2) * cos(pi * z / H)
    f_poly = (1.0 - 4.0 * (R_mesh ** 2)) * np.cos(np.pi * Z_mesh / 0.5)
    fr_poly, frr_poly, Lap_poly = compute_cylindrical_laplacian_r(f_poly, r_grid)

    # Machine-precision match: Lap_r[0, :] == 2 * frr[0, :]
    assert np.allclose(Lap_poly[0, :], 2.0 * frr_poly[0, :], atol=1e-12)
    assert np.allclose(fr_poly[0, :], 0.0, atol=1e-12)

    # Exact analytical comparison: d^2 f / dr^2 at r=0 is -8 * cos(pi*z/H)
    # Lap_r(f) at r=0 is 2 * (-8) * cos(pi*z/H) = -16 * cos(pi*z/H)
    exact_d2f_dr2_zero = -8.0 * np.cos(np.pi * z_grid / 0.5)
    exact_lap_zero = 2.0 * exact_d2f_dr2_zero
    assert np.allclose(Lap_poly[0, :], exact_lap_zero, rtol=1e-3, atol=1e-3)

    # Profile 2: Gaussian radial field f(r, z) = exp(-r^2 / (2 * sigma^2))
    sigma = 0.08
    f_gauss = np.exp(-(R_mesh ** 2) / (2.0 * (sigma ** 2)))
    fr_g, frr_g, Lap_g = compute_cylindrical_laplacian_r(f_gauss, r_grid)
    assert np.allclose(Lap_g[0, :], 2.0 * frr_g[0, :], atol=1e-12)
    assert np.allclose(fr_g[0, :], 0.0, atol=1e-12)


def test_mode_derivative_consistency_and_symmetry(pod_artifacts):
    """Verify spatial derivatives on POD modes satisfy symmetry and boundary rules."""
    pod_modes = pod_artifacts["pod_modes"]
    r_grid = pod_artifacts["r_grid"]
    z_grid = pod_artifacts["z_grid"]

    # Compute dedicated cylindrical derivatives on Mode 1
    derivs = compute_cylindrical_derivatives(pod_modes[0], r_grid, z_grid)
    assert "z" in derivs and "zz" in derivs
    assert "r" in derivs and "rr" in derivs
    assert "Lap_r" in derivs and "Lap_tot" in derivs

    # Check centerline parity: d_r phi(0, z) == 0 within machine precision
    assert np.allclose(derivs["r"][0, :], 0.0, atol=1e-12)

    # Check L'Hopital identity: Lap_r[0, :] == 2 * rr[0, :]
    assert np.allclose(derivs["Lap_r"][0, :], 2.0 * derivs["rr"][0, :], atol=1e-12)


def test_operator_dimensions_across_ranks(pod_artifacts):
    """Verify operator matrices and vectors have correct dimensional shapes."""
    pod_modes = pod_artifacts["pod_modes"]
    T_mean_2d = pod_artifacts["T_mean_2d"]
    r_grid = pod_artifacts["r_grid"]
    z_grid = pod_artifacts["z_grid"]
    W_2d = pod_artifacts["W_2d"]

    for r in [1, 2, 3, 5]:
        ops = compute_galerkin_operators(
            pod_modes, T_mean_2d, r_grid, z_grid, W_2d, rank=r
        )
        assert ops["L"].shape == (r, r)
        assert ops["A"].shape == (r, r)
        assert ops["W"].shape == (r, r)
        assert ops["F0"].shape == (r,)
        assert ops["Fu"].shape == (r,)
        assert ops["Bin"].shape == (r,)
        assert ops["Bwall"].shape == (r,)
        assert ops["Bu_in"].shape == (r,)
        assert ops["Bu"].shape == (r,)

        # Bin must be identically zero (no direct uncoupled Tin drive)
        assert np.allclose(ops["Bin"], 0.0, atol=1e-15)

        # W must be diagonal with c_wall * I
        c_wall = DEFAULT_WENDY_2D_COEFFICIENTS["c_wall"]
        assert np.allclose(ops["W"], c_wall * np.eye(r), atol=1e-15)


def test_spectral_dissipativity_unforced(pod_artifacts):
    """Verify strict asymptotic dissipativity: max Re(lambda(L)) < 0 across all ranks."""
    pod_modes = pod_artifacts["pod_modes"]
    T_mean_2d = pod_artifacts["T_mean_2d"]
    r_grid = pod_artifacts["r_grid"]
    z_grid = pod_artifacts["z_grid"]
    W_2d = pod_artifacts["W_2d"]

    for r in [1, 2, 3, 5]:
        ops = compute_galerkin_operators(
            pod_modes, T_mean_2d, r_grid, z_grid, W_2d, rank=r
        )
        audit = audit_operator_stability(ops["L"], ops["A"])
        assert audit["is_stable_L"], f"Rank {r} linear operator L is not strictly dissipative!"
        assert audit["spectral_abscissa"] < 0.0
        assert audit["max_re_L"] < 0.0
        assert np.all(np.real(audit["eigvals_L"]) < 0.0)


def test_forced_spectrum_stability(pod_artifacts):
    """Verify instantaneous stability Re(lambda(L + u*A)) < 0 across flow range."""
    pod_modes = pod_artifacts["pod_modes"]
    T_mean_2d = pod_artifacts["T_mean_2d"]
    r_grid = pod_artifacts["r_grid"]
    z_grid = pod_artifacts["z_grid"]
    W_2d = pod_artifacts["W_2d"]

    flows_kg_h = [0.0, 10.0, 30.0, 50.0]
    for r in [1, 2, 3, 5]:
        ops = compute_galerkin_operators(
            pod_modes, T_mean_2d, r_grid, z_grid, W_2d, rank=r
        )
        audit = audit_operator_stability(ops["L"], ops["A"], u_range=flows_kg_h)
        assert audit["all_forced_stable"], f"Rank {r} unstable under forced advection!"

        for flow in flows_kg_h:
            f_res = audit["forced_results"][flow]
            assert f_res["is_stable"], f"Rank {r} unstable at u = {flow} kg/h!"
            assert f_res["max_re"] < 0.0


def test_unforced_autonomous_monotonic_decay(pod_artifacts):
    """Verify unforced autonomous trajectory da/dt = L*a decays monotonically."""
    pod_modes = pod_artifacts["pod_modes"]
    T_mean_2d = pod_artifacts["T_mean_2d"]
    r_grid = pod_artifacts["r_grid"]
    z_grid = pod_artifacts["z_grid"]
    W_2d = pod_artifacts["W_2d"]

    for r in [1, 2, 3, 5]:
        ops = compute_galerkin_operators(
            pod_modes, T_mean_2d, r_grid, z_grid, W_2d, rank=r
        )
        # Create unforced operator copy with zero affine drives
        ops_unforced = dict(ops)
        ops_unforced["F0"] = np.zeros(r)
        ops_unforced["Fu"] = np.zeros(r)
        ops_unforced["Bin"] = np.zeros(r)
        ops_unforced["Bwall"] = np.zeros(r)
        ops_unforced["Bu_in"] = np.zeros(r)
        ops_unforced["Bu"] = np.zeros(r)

        t_eval = np.linspace(0.0, 30000.0, 50)
        a0 = np.ones(r, dtype=np.float64)

        sim = simulate_galerkin_ode(
            t_eval, a0, ops_unforced, u_func=lambda t: 0.0, Tin_func=lambda t: 0.0, Twall_func=lambda t: 0.0
        )
        assert sim["success"]
        norms = np.linalg.norm(sim["a"], axis=1)
        # Verify decay from initial state
        assert norms[-1] < norms[0]
        # Verify monotonic non-increasing property within numerical tolerance
        diffs = np.diff(norms)
        assert np.all(diffs <= 1e-7)


def test_pipeline_execution_and_artifacts(tmp_path):
    """Verify full pipeline executes and creates valid .npz and .md artifacts."""
    npz_in = os.path.join(PROJECT_ROOT, "output", "data", "cylindrical_pod_modes.npz")
    npz_out = str(tmp_path / "test_galerkin_operators.npz")
    report_out = str(tmp_path / "test_galerkin_report.md")

    pipeline_res = run_galerkin_pipeline(
        npz_input_path=npz_in,
        npz_output_path=npz_out,
        report_output_path=report_out,
        ranks=(1, 2, 3, 5),
    )

    assert os.path.exists(npz_out)
    assert os.path.exists(report_out)
    assert os.path.getsize(npz_out) > 0
    assert os.path.getsize(report_out) > 0

    with np.load(npz_out) as d:
        for r in (1, 2, 3, 5):
            assert f"L_r{r}" in d
            assert f"A_r{r}" in d
            assert f"F0_r{r}" in d
        assert "L" in d and "A" in d

    with open(report_out, "r", encoding="utf-8") as f:
        content = f.read()
        assert "Phase A-Sym 3 Summary Report" in content
        assert "Operator Spectral Stability Audit" in content

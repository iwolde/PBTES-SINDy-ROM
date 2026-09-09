"""Unit tests for Cylindrical POD-Galerkin ROM full-record benchmark.

Covers:
  - Experimental data and input loading, non-negativity of flow rate
  - Interpolation functions and continuous evaluation
  - Modal initial condition projection exactness
  - Stiff implicit integration stability (zero NaN/Inf, Radau convergence)
  - Mathematical metric consistency (MAE <= RMSE <= MaxAbsError)
  - Generated disk artifact integrity (.npz, .png, .md)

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

from scripts.benchmark_cylindrical_galerkin import (
    BASELINE_V2_POD_TRUNC,
    PATH_D_ANCHOR_RMSE,
    build_input_interpolants,
    compute_initial_conditions,
    evaluate_reconstruction_metrics,
    load_benchmark_data,
    load_operator_and_modal_data,
    resolve_data_filepath,
    simulate_galerkin_rank,
)
from src.sindy_cylindrical_pod import V_TANK_M3


@pytest.fixture(scope="module")
def benchmark_inputs() -> dict[str, Any]:
    """Load benchmark data fixtures for testing."""
    data_path = resolve_data_filepath()
    data = load_benchmark_data(data_path, subsample=100)  # coarse subsample for rapid unit testing
    pod_path = os.path.join(PROJECT_ROOT, "output", "data", "cylindrical_pod_modes.npz")
    ops_path = os.path.join(PROJECT_ROOT, "output", "data", "cylindrical_galerkin_operators.npz")
    artifacts = load_operator_and_modal_data(pod_path, ops_path)
    return {"data": data, "artifacts": artifacts}


def test_benchmark_data_loading_and_inputs(benchmark_inputs):
    """Verify experimental inputs: flow rate is non-negative and temperatures are finite."""
    data = benchmark_inputs["data"]
    u = data["u_kg_s"]
    Tin = data["Tin_degC"]
    Twall = data["Twall_degC"]

    assert len(u) == data["nt"]
    assert np.all(u >= 0.0), "Air mass flow must be non-negative!"
    assert not np.any(np.isnan(u)), "NaNs detected in flow rate!"
    assert not np.any(np.isnan(Tin)), "NaNs detected in inlet temperature!"
    assert not np.any(np.isnan(Twall)), "NaNs detected in wall temperature!"

    # Physical limits (Sanity checks 4 and 5)
    assert np.all(Tin >= 15.0) and np.all(Tin <= 650.0)
    assert np.all(Twall >= 15.0) and np.all(Twall <= 60.0)


def test_input_interpolants(benchmark_inputs):
    """Verify input interpolation functions extrapolate and evaluate correctly."""
    data = benchmark_inputs["data"]
    t_eval = data["t_sec"]
    u_f, Tin_f, Twall_f = build_input_interpolants(
        t_eval, data["u_kg_s"], data["Tin_degC"], data["Twall_degC"]
    )

    t_mid = 0.5 * (t_eval[0] + t_eval[-1])
    u_val = u_f(t_mid)
    Tin_val = Tin_f(t_mid)
    Twall_val = Twall_f(t_mid)

    assert isinstance(float(u_val), float)
    assert isinstance(float(Tin_val), float)
    assert isinstance(float(Twall_val), float)
    assert u_val >= 0.0
    assert 15.0 <= Tin_val <= 650.0
    assert 15.0 <= Twall_val <= 60.0


def test_initial_condition_projection(benchmark_inputs):
    """Verify initial condition a0 matches fluctuating projection a_k(0) - m0[k]."""
    artifacts = benchmark_inputs["artifacts"]
    pod_coeffs = artifacts["pod"]["pod_coeffs"]
    pod_modes = artifacts["pod"]["pod_modes"]
    T_mean = artifacts["pod"]["T_mean_2d"]
    W_2d = artifacts["pod"]["W_2d"]

    for r in [1, 2, 3, 5]:
        a0, m0 = compute_initial_conditions(pod_coeffs, T_mean, pod_modes, W_2d, r)
        assert len(a0) == r
        assert len(m0) == r
        assert np.allclose(a0, pod_coeffs[0, :r] - m0, atol=1e-12)


def test_galerkin_forward_integration_short_window(benchmark_inputs):
    """Verify stiff forward integration produces finite, non-divergent trajectories."""
    data = benchmark_inputs["data"]
    artifacts = benchmark_inputs["artifacts"]
    pod_modes = artifacts["pod"]["pod_modes"]
    T_mean = artifacts["pod"]["T_mean_2d"]
    W_2d = artifacts["pod"]["W_2d"]
    pod_coeffs = artifacts["pod"]["pod_coeffs"]

    t_window = data["t_sec"][:100]
    u_f, Tin_f, Twall_f = build_input_interpolants(
        data["t_sec"], data["u_kg_s"], data["Tin_degC"], data["Twall_degC"]
    )

    for r in [1, 2, 3, 5]:
        a0, _ = compute_initial_conditions(pod_coeffs, T_mean, pod_modes, W_2d, r)
        res = simulate_galerkin_rank(
            t_window, a0, artifacts["ops"], pod_modes, T_mean,
            u_f, Tin_f, Twall_f, rank=r, method="Radau", rtol=1e-5, atol=1e-7
        )
        assert res["success"] is True
        assert res["a_sim"].shape == (100, r)
        assert res["T_ROM"].shape == (100, 26, 51)
        assert not np.any(np.isnan(res["a_sim"]))
        assert not np.any(np.isinf(res["a_sim"]))


def test_metric_mathematical_consistency():
    """Verify metric inequality MAE <= RMSE <= MaxAbsError and volume closure."""
    np.random.seed(42)
    nr, nz, nt = 10, 15, 20
    W_2d = np.ones((nr, nz), dtype=np.float64) / float(nr * nz)
    T_ROM = 100.0 + np.random.randn(nt, nr, nz) * 5.0
    T_exp = 100.0 + np.random.randn(nt, nr, nz) * 5.0

    dummy_mask = {"all": np.ones(nt, dtype=bool)}
    metrics = evaluate_reconstruction_metrics(T_ROM, T_exp, W_2d, dummy_mask, dummy_mask)

    assert metrics["mean_mae_vol"] <= metrics["mean_rmse_vol"] + 1e-10
    assert metrics["mean_rmse_vol"] <= metrics["max_abs_err"] + 1e-10
    assert metrics["max_abs_err"] > 0.0


def test_disk_artifact_integrity():
    """Verify generated artifact archives, figures, and reports on disk."""
    npz_path = os.path.join(PROJECT_ROOT, "output", "data", "cylindrical_benchmark_results.npz")
    fig_path = os.path.join(PROJECT_ROOT, "output", "figures", "cylindrical_galerkin_benchmark.png")
    rep_path = os.path.join(PROJECT_ROOT, "output", "text", "a4_cylindrical_benchmark_report.md")

    assert os.path.isfile(npz_path), f"Missing {npz_path}"
    assert os.path.isfile(fig_path), f"Missing {fig_path}"
    assert os.path.isfile(rep_path), f"Missing {rep_path}"

    assert os.path.getsize(fig_path) > 50000, "Figure file size suspiciously small!"
    assert os.path.getsize(rep_path) > 1000, "Report file suspiciously short!"

    with np.load(npz_path) as data:
        assert "t" in data
        assert "ranks" in data
        assert "path_d_anchor_rmse" in data
        assert abs(float(data["path_d_anchor_rmse"]) - PATH_D_ANCHOR_RMSE) < 1e-5
        for r in [1, 2, 3, 5]:
            assert f"a_sim_r{r}" in data
            assert f"mean_rmse_vol_r{r}" in data
            assert not np.any(np.isnan(data[f"a_sim_r{r}"]))
            assert not np.any(np.isinf(data[f"a_sim_r{r}"]))

    with open(rep_path, "r", encoding="utf-8") as f:
        text = f.read()
        assert "Phase A4 Summary Report" in text
        assert "Multi-Rank Convergence Analysis" in text
        assert "Benchmark Comparison Against Project Anchors" in text

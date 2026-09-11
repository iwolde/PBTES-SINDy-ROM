"""Unit tests for scripts/audit_rank_inversion_amplification.py.

# @verified: physics-consistent
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.audit_rank_inversion_amplification import (
    DEFAULT_OPS_NPZ,
    audit_linear_operator_l,
    build_markdown_report,
    compile_amplification_metrics,
    compute_radial_biot_number,
    load_galerkin_operators,
)


def test_load_galerkin_operators() -> None:
    """Verify loading of operator archive and presence of matrix L."""
    data = load_galerkin_operators(DEFAULT_OPS_NPZ)
    assert "L" in data
    assert data["L"].shape == (3, 3)


def test_audit_linear_operator_l_properties() -> None:
    """Verify matrix L entries, cross-coupling ratio, and strict stability."""
    data = load_galerkin_operators(DEFAULT_OPS_NPZ)
    audit = audit_linear_operator_l(data["L"])

    # Specific matrix entries
    assert audit["L_00"] == pytest.approx(-8.52060357e-06, rel=1e-5)
    assert audit["L_20"] == pytest.approx(-1.72462526e-05, rel=1e-5)
    assert audit["L_22"] == pytest.approx(-7.27665891e-05, rel=1e-5)

    # Coupling ratio |L_31| / |L_11| ~ 2.024
    assert audit["coupling_ratio_31_11"] == pytest.approx(2.024065, rel=1e-4)

    # Spectral properties
    assert audit["strictly_stable"] is True
    assert audit["spectral_abscissa"] < 0.0
    assert audit["spectral_abscissa"] == pytest.approx(-3.174268e-06, rel=1e-5)
    assert audit["cond_L"] == pytest.approx(24.54, rel=1e-2)


def test_compute_radial_biot_number() -> None:
    """Verify radial thermal conductivity and Biot number calculation."""
    biot = compute_radial_biot_number()

    # k_eff_r = (rho c)_b * alpha_r = 1.512e6 * 5.2282e-8 = 0.079050384 W/(m K)
    assert biot["k_eff_r_W_mK"] == pytest.approx(0.079050384, rel=1e-5)

    # Bi_r = U_wall * R / k_eff_r = 0.5021 * 0.25 / 0.079050384 = 1.587911
    assert biot["Bi_r"] == pytest.approx(1.587911, rel=1e-4)
    assert 1.58 < biot["Bi_r"] < 1.60


def test_compile_amplification_metrics_and_rank_inversion() -> None:
    """Verify static vs dynamic error amplification and rank inversion."""
    metrics = compile_amplification_metrics()

    # Verify Ranks
    assert set(metrics.keys()) == {1, 2, 3}

    # Rank 1: 17.11 K -> 56.41 K (3.30x)
    assert metrics[1]["amp_active"] == pytest.approx(3.30, rel=1e-2)

    # Rank 2: 6.79 K -> 28.53 K (4.20x)
    assert metrics[2]["amp_active"] == pytest.approx(4.20, rel=1e-2)

    # Rank 3: 4.28 K -> 59.85 K (13.98x)
    assert metrics[3]["amp_active"] == pytest.approx(13.98, rel=1e-2)

    # Global amplification: Rank 2 = 10.01x, Rank 3 = 30.50x
    assert metrics[2]["amp_global"] == pytest.approx(10.01, rel=1e-2)
    assert metrics[3]["amp_global"] == pytest.approx(30.50, rel=1e-2)

    # Physical / Dynamical Rank Inversion Check:
    # Static POD error strictly decreases: r=3 < r=2
    assert metrics[3]["static_pod_rmse"] < metrics[2]["static_pod_rmse"]
    # Dynamic active RMSE inverts: r=3 > r=2
    assert metrics[3]["dynamic_active_rmse"] > metrics[2]["dynamic_active_rmse"]
    # Dynamic global RMSE inverts: r=3 > r=2
    assert metrics[3]["dynamic_global_rmse"] > metrics[2]["dynamic_global_rmse"]


def test_build_markdown_report_content() -> None:
    """Verify markdown report generation and essential section headers."""
    data = load_galerkin_operators(DEFAULT_OPS_NPZ)
    audit = audit_linear_operator_l(data["L"])
    biot = compute_radial_biot_number()
    metrics = compile_amplification_metrics()

    report = build_markdown_report(audit, biot, metrics)
    assert "RANK INVERSION" in report
    assert "1.5879" in report
    assert "2.02" in report
    assert "30.50x" in report
    assert "13.98x" in report

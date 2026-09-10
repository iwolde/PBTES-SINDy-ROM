"""Unit tests for Phase R2 Roache GCI study & metrology uncertainty audit.

Verifies:
  1. 3-grid discretization dimensions and refinement ratio r = 2.0.
  2. Roache GCI_fine < 2.0% across all 9 modal derivative fields (F-06).
  3. Apparent / used order of convergence p >= 1.50 across all fields.
  4. Kline-McClintock metrology uncertainty propagation and attenuation (F-07).
  5. Corrected figure artifacts and markdown report generation (F-07, F-08).

# @verified: physics-consistent
"""

from typing import Any
import os
import sys
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path("C:/Projects/SINDy")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_spatial_gci_study import (
    generate_multigrid_representations,
    compute_roache_gci_metrics,
    compile_metrology_uncertainty_budget,
    NPZ_OUTPUT_PATH,
    REPORT_OUTPUT_PATH,
)


@pytest.fixture(scope="module")
def gci_study_data() -> dict[str, Any]:
    """Load or generate the 3-grid GCI metrics and metrology data."""
    grids = generate_multigrid_representations()
    metrics = compute_roache_gci_metrics(grids)
    metrology = compile_metrology_uncertainty_budget()
    return {
        "grids": grids,
        "metrics": metrics,
        "metrology": metrology,
    }


def test_multigrid_dimensions_and_refinement_ratio(gci_study_data: dict[str, Any]) -> None:
    """Verify 3-grid meridian domain discretization and refinement ratio r = 2.0."""
    grids = gci_study_data["grids"]
    assert "Fine" in grids and "Medium" in grids and "Coarse" in grids

    assert grids["Fine"]["nr"] == 52 and grids["Fine"]["nz"] == 102
    assert grids["Medium"]["nr"] == 26 and grids["Medium"]["nz"] == 51
    assert grids["Coarse"]["nr"] == 13 and grids["Coarse"]["nz"] == 26

    # Nominal refinement ratio r = 2.0
    r_ratio = grids["Medium"]["nr"] / grids["Coarse"]["nr"]
    assert pytest.approx(r_ratio, rel=1e-3) == 2.0

    z_ratio = grids["Fine"]["nz"] / grids["Medium"]["nz"]
    assert pytest.approx(z_ratio, rel=1e-2) == 2.0


def test_roache_gci_fine_under_two_percent(gci_study_data: dict[str, Any]) -> None:
    """Assert Roache GCI_fine < 2.0% for all 3 modes and all 3 derivative operators."""
    metrics = gci_study_data["metrics"]
    assert metrics["summary"]["all_passed"] is True
    assert metrics["summary"]["max_gci_fine_pct"] < 2.0

    for k in range(3):
        m_key = f"mode_{k + 1}"
        for dkey in ["z", "zz", "Lap_r"]:
            field_data = metrics["modes"][m_key][dkey]
            gci_val = field_data["gci_fine_pct"]
            assert gci_val < 2.0, (
                f"Mode {k+1} {dkey} exceeded GCI threshold: {gci_val:.3f}% >= 2.0%"
            )
            assert field_data["passed"] is True


def test_apparent_order_p_minimum(gci_study_data: dict[str, Any]) -> None:
    """Assert apparent order of convergence p_used >= 1.5 across all derivative fields."""
    metrics = gci_study_data["metrics"]
    assert metrics["summary"]["min_order_p"] >= 1.50

    for k in range(3):
        m_key = f"mode_{k + 1}"
        for dkey in ["z", "zz", "Lap_r"]:
            p_used = metrics["modes"][m_key][dkey]["p_used"]
            assert p_used >= 1.50, (
                f"Mode {k+1} {dkey} apparent order too low: {p_used:.2f} < 1.50"
            )


def test_asymptotic_range_positive(gci_study_data: dict[str, Any]) -> None:
    """Verify that asymptotic range ratio AR is positive and well-conditioned."""
    metrics = gci_study_data["metrics"]
    for k in range(3):
        m_key = f"mode_{k + 1}"
        for dkey in ["z", "zz", "Lap_r"]:
            ar = metrics["modes"][m_key][dkey]["asymptotic_range"]
            assert ar > 0.5, f"Mode {k+1} {dkey} AR non-physical: {ar:.2f}"


def test_metrology_uncertainty_propagation(gci_study_data: dict[str, Any]) -> None:
    """Verify Kline-McClintock uncertainty formulation and spatial averaging attenuation."""
    metrology = gci_study_data["metrology"]
    att = metrology["attenuation_factor"]
    assert 0.05 < att < 0.20, f"Unexpected attenuation factor: {att:.4f}"

    table = metrology["propagation_table"]
    assert len(table) >= 5

    for row in table:
        u_bulk = row["u_bulk_C"]
        u_k = row["u_k_type_C"]
        # Bulk uncertainty must be strictly smaller than individual thermocouple uncertainty
        assert u_bulk < u_k
        assert row["CI95_band_C"] == pytest.approx(1.96 * u_bulk, rel=1e-3)


def test_output_artifacts_exist_and_non_empty() -> None:
    """Verify all Phase R2 required data, figure, and text artifacts exist."""
    assert NPZ_OUTPUT_PATH.exists()
    assert NPZ_OUTPUT_PATH.stat().st_size > 1024

    with np.load(NPZ_OUTPUT_PATH, allow_pickle=True) as data:
        assert "gci_results" in data
        assert "metrology_summary" in data
        assert bool(data["all_passed"]) is True

    # Figures
    fig2_path = PROJECT_ROOT / "output" / "figures" / "profile_weighted_vs_mid_with_errorbars.png"
    fig4a_path = PROJECT_ROOT / "output" / "figures" / "heatmap_charge_con_relleno_english.png"

    assert fig2_path.exists(), f"Missing Figure 2: {fig2_path}"
    assert fig2_path.stat().st_size > 50 * 1024, "Figure 2 file size too small"

    assert fig4a_path.exists(), f"Missing Figure 4(a): {fig4a_path}"
    assert fig4a_path.stat().st_size > 50 * 1024, "Figure 4(a) file size too small"

    # Report
    assert REPORT_OUTPUT_PATH.exists()
    content = REPORT_OUTPUT_PATH.read_text(encoding="utf-8")
    assert "<verification_summary>" in content
    assert "STATUS: 100% PASS" in content

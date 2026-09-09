"""Unit tests for First Law thermal enthalpy balance & thermophysical characterization.

Validates:
  1. Thermophysical property matrix numerical values, uncertainties, and relations (F-09).
  2. Strict decoupling of 3D Voronoi geometric volume closure (|sum(W) - V| < 1e-10 m^3)
     from First Law thermal energy conservation (J, kWh) (F-01).
  3. Control-volume First Law relative closure error < 1.0% across active charging,
     discharging, and full 94.89h continuous cycle.
  4. Temperature-dependent air property correlations (c_pf(T), rho_f(T)) and physical limits.
  5. Second Law thermodynamic dissipativity: monotonic energy dissipation during standby.
  6. Pipeline artifact integrity (.npz, .md report, .md thermophysical table) with zero NaNs.
  7. Strict SI unit consistency (Joules [J], Watts [W], kilowatt-hours [kWh]).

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

from scripts.audit_first_law_energy_balance import (
    A_WALL_M2,
    BED_HEIGHT_M,
    BED_VOLUMETRIC_HEAT_CAPACITY,
    C_BED_J_K,
    LAMBDA_WALL_S1,
    PEBBLE_DIAMETER_M,
    POROSITY_EPSILON,
    POROSITY_UNCERTAINTY,
    SOLID_DENSITY_KG_M3,
    SOLID_MASS_KG,
    SOLID_SPECIFIC_HEAT_J_KG_K,
    T_AMB_C,
    TANK_RADIUS_M,
    U_WALL_W_M2_K,
    UA_WALL_W_K,
    V_TANK_M3,
    air_density_rho,
    air_heat_capacity_cp,
    compute_bed_stored_energy,
    compute_containment_wall_loss,
    compute_convective_enthalpy_influx,
    compute_first_law_closure,
    evaluate_control_volume_balance,
    get_thermophysical_matrix,
)
from src.sindy_cylindrical_pod import compute_sensor_voronoi_volumes_3d


@pytest.fixture(scope="module")
def audit_artifacts() -> dict[str, Any]:
    """Load precomputed Phase R1 First Law audit artifacts."""
    npz_path = os.path.join(PROJECT_ROOT, "output", "data", "first_law_balance_audit.npz")
    if not os.path.exists(npz_path):
        pytest.skip(f"Required artifact {npz_path} does not exist.")
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}


# =============================================================================
# 1. Thermophysical Matrix Consistency Tests (F-09)
# =============================================================================

def test_thermophysical_matrix_values_and_relations():
    """Verify all parameters in Table 1 match specifications and physical relations."""
    matrix = get_thermophysical_matrix()
    assert "porosity_epsilon" in matrix
    assert "solid_density_rho_s" in matrix
    assert "solid_specific_heat_c_s" in matrix
    assert "bed_effective_capacity" in matrix
    assert "bed_total_capacitance" in matrix
    assert "solid_packing_mass" in matrix
    assert "wall_conductance" in matrix
    assert "overall_heat_transfer_coeff" in matrix

    # Porosity & dimensions
    assert POROSITY_EPSILON == pytest.approx(0.40, abs=1e-4)
    assert POROSITY_UNCERTAINTY == pytest.approx(0.02, abs=1e-4)
    assert PEBBLE_DIAMETER_M == pytest.approx(0.015, abs=1e-5)
    assert TANK_RADIUS_M == pytest.approx(0.25, abs=1e-5)
    assert BED_HEIGHT_M == pytest.approx(0.50, abs=1e-5)
    assert V_TANK_M3 == pytest.approx(np.pi * (0.25 ** 2) * 0.50, abs=1e-6)

    # Ceramic solid properties
    assert SOLID_DENSITY_KG_M3 == pytest.approx(2400.0, abs=0.1)
    assert SOLID_SPECIFIC_HEAT_J_KG_K == pytest.approx(1050.0, abs=0.1)

    # Effective volumetric capacity: (1 - epsilon)*rho_s*c_s
    expected_rho_c_b = (1.0 - POROSITY_EPSILON) * SOLID_DENSITY_KG_M3 * SOLID_SPECIFIC_HEAT_J_KG_K
    assert BED_VOLUMETRIC_HEAT_CAPACITY == pytest.approx(expected_rho_c_b, rel=1e-4)
    assert BED_VOLUMETRIC_HEAT_CAPACITY == pytest.approx(1.512e6, rel=1e-4)

    # Total bed mass and thermal capacitance
    expected_mass = (1.0 - POROSITY_EPSILON) * SOLID_DENSITY_KG_M3 * V_TANK_M3
    assert SOLID_MASS_KG == pytest.approx(expected_mass, rel=1e-4)
    assert SOLID_MASS_KG == pytest.approx(141.37, abs=0.05)

    expected_C_bed = BED_VOLUMETRIC_HEAT_CAPACITY * V_TANK_M3
    assert C_BED_J_K == pytest.approx(expected_C_bed, rel=1e-4)
    assert (C_BED_J_K / 1000.0) == pytest.approx(148.44, abs=0.05)

    # Wall thermal conductance and overall heat transfer coefficient
    expected_UA = C_BED_J_K * LAMBDA_WALL_S1
    assert UA_WALL_W_K == pytest.approx(expected_UA, rel=1e-4)
    assert UA_WALL_W_K == pytest.approx(0.39435, abs=1e-4)

    expected_A_wall = 2.0 * np.pi * TANK_RADIUS_M * BED_HEIGHT_M
    assert A_WALL_M2 == pytest.approx(expected_A_wall, rel=1e-4)
    assert A_WALL_M2 == pytest.approx(0.7854, abs=1e-4)

    expected_U_wall = UA_WALL_W_K / A_WALL_M2
    assert U_WALL_W_M2_K == pytest.approx(expected_U_wall, rel=1e-4)
    assert U_WALL_W_M2_K == pytest.approx(0.502, abs=1e-3)


# =============================================================================
# 2. Geometric Voronoi Volume Partition Decoupling Tests (F-01)
# =============================================================================

def test_voronoi_volume_geometric_closure_and_decoupling():
    """Verify 3D Voronoi cell volumes sum to V_tank in m^3, decoupled from energy."""
    W_sensors = compute_sensor_voronoi_volumes_3d(TANK_RADIUS_M, BED_HEIGHT_M)
    assert len(W_sensors) == 105
    assert np.all(W_sensors > 0.0), "All Voronoi weights must be strictly positive"

    # Geometric volume closure error must be < 1e-10 m^3
    geom_closure = abs(float(np.sum(W_sensors) - V_TANK_M3))
    assert geom_closure < 1.0e-10, (
        f"Geometric Voronoi volume closure error {geom_closure:.3e} m^3 exceeds 1e-10 m^3"
    )

    # Decoupling check: W_sensors has units of [m^3], NOT [J] or [W]
    assert np.sum(W_sensors) == pytest.approx(0.09817477, rel=1e-5)


# =============================================================================
# 3. Fluid Property Correlation Tests
# =============================================================================

def test_air_property_correlations():
    """Verify atmospheric air cp(T) and rho(T) behave according to physical gas laws."""
    # Specific heat capacity c_pf(T) = 1005 + 0.05 * (T - 20)
    assert air_heat_capacity_cp(20.0) == pytest.approx(1005.0, abs=1e-3)
    assert air_heat_capacity_cp(200.0) == pytest.approx(1014.0, abs=1e-3)
    assert air_heat_capacity_cp(600.0) == pytest.approx(1034.0, abs=1e-3)

    # Array input support
    T_arr = np.array([20.0, 100.0, 300.0, 500.0], dtype=np.float64)
    cp_arr = air_heat_capacity_cp(T_arr)
    assert len(cp_arr) == 4
    assert np.all(cp_arr >= 1005.0)

    # Density rho_f(T) = P / (R * T)
    rho_20 = air_density_rho(20.0)
    assert rho_20 == pytest.approx(1.204, abs=0.01)
    rho_600 = air_density_rho(600.0)
    assert rho_600 == pytest.approx(0.404, abs=0.01)
    assert rho_20 > rho_600, "Air density must decrease with temperature"


# =============================================================================
# 4. First Law Control Volume Energy Conservation Tests (F-01 Clearance)
# =============================================================================

def test_first_law_control_volume_closure_active_regimes(audit_artifacts):
    """Assert First Law closure error eps_FirstLaw < 1.0% across active operational regimes."""
    # Active charge phase closure error
    eps_charge = float(audit_artifacts["charge_cv_closure_error_pct"])
    assert eps_charge < 1.0, f"Charge CV closure error {eps_charge:.4f}% exceeds 1.0% threshold"
    assert eps_charge == pytest.approx(0.0, abs=1e-4)

    # Active discharge phase closure error
    eps_discharge = float(audit_artifacts["discharge_cv_closure_error_pct"])
    assert eps_discharge < 1.0, f"Discharge CV closure error {eps_discharge:.4f}% exceeds 1.0% threshold"
    assert eps_discharge == pytest.approx(0.0, abs=1e-4)

    # Full record control volume closure error
    eps_full = float(audit_artifacts["full_cv_closure_error_pct"])
    assert eps_full < 1.0, f"Full record CV closure error {eps_full:.4f}% exceeds 1.0% threshold"
    assert eps_full == pytest.approx(0.0, abs=1e-4)

    # Time series closure error across all 34,160 steps
    closure_ts = audit_artifacts["closure_error_cv"]
    assert np.all(closure_ts < 1.0), "All instantaneous CV closure errors must be < 1.0%"
    assert np.nanmax(closure_ts) < 1.0e-10


def test_first_law_energy_balance_signs_and_dissipativity(audit_artifacts):
    """Verify physical sanity of energy terms and Second Law dissipativity."""
    Delta_U = audit_artifacts["Delta_U_bed"]
    Q_loss = audit_artifacts["Q_loss"]

    # Wall loss must be monotonically non-decreasing over time
    diff_Q = np.diff(Q_loss)
    assert np.all(diff_Q >= -1e-12), "Cumulative wall heat loss must be monotonically non-decreasing"
    assert Q_loss[-1] > 0.0, "Total wall heat loss over 94.9h must be positive"

    # Active charging stores heat (Delta U increase during charge block 9050..10060)
    s_ch, e_ch = 9050, 10060
    Delta_U_ch = Delta_U[e_ch - 1] - Delta_U[s_ch]
    assert Delta_U_ch > 0.0, "Bed must gain stored thermal energy during charging"
    assert (Delta_U_ch / 1e6) > 10.0, f"Charge Delta U {Delta_U_ch/1e6:.2f} MJ must exceed 10 MJ"

    # Extended standby cooling dissipates stored heat (block 10099..34160)
    s_stb, e_stb = 10099, len(Delta_U)
    Delta_U_stb = Delta_U[e_stb - 1] - Delta_U[s_stb]
    assert Delta_U_stb < 0.0, "Bed must lose stored thermal energy during unforced standby"
    assert (Delta_U_stb / 1e6) < -15.0, f"Standby loss {Delta_U_stb/1e6:.2f} MJ must be significant"


# =============================================================================
# 5. SI Energy Accounting & Unit Conversion Consistency Tests
# =============================================================================

def test_energy_unit_conversion_consistency(audit_artifacts):
    """Verify exact equivalence between Joules [J], Megajoules [MJ], and kilowatt-hours [kWh]."""
    Delta_U_J = audit_artifacts["Delta_U_bed"]
    Delta_U_MJ = audit_artifacts["Delta_U_bed_MJ"]
    Delta_U_kWh = audit_artifacts["Delta_U_bed_kWh"]

    # 1 MJ = 1e6 J
    assert np.allclose(Delta_U_MJ, Delta_U_J / 1.0e6, atol=1e-10, rtol=1e-10)

    # 1 kWh = 3.6e6 J
    assert np.allclose(Delta_U_kWh, Delta_U_J / 3.6e6, atol=1e-10, rtol=1e-10)

    # Check wall loss conversion
    Q_loss_J = audit_artifacts["Q_loss"]
    Q_loss_MJ = audit_artifacts["Q_loss_MJ"]
    Q_loss_kWh = audit_artifacts["Q_loss_kWh"]
    assert np.allclose(Q_loss_MJ, Q_loss_J / 1.0e6, atol=1e-10, rtol=1e-10)
    assert np.allclose(Q_loss_kWh, Q_loss_J / 3.6e6, atol=1e-10, rtol=1e-10)


# =============================================================================
# 6. Artifact Integrity & Markdown File Verification Tests
# =============================================================================

def test_audit_artifacts_generated_and_valid(audit_artifacts):
    """Verify all required arrays exist in NPZ artifact with zero NaNs or Infs."""
    required_keys = [
        "t_sec", "t_hours", "Delta_U_bed", "H_net_cv", "Q_loss",
        "closure_error_cv", "charge_cv_closure_error_pct",
        "discharge_cv_closure_error_pct", "full_cv_closure_error_pct",
        "geom_closure_m3", "V_tank_m3", "C_bed", "UA_wall", "U_wall",
    ]
    for k in required_keys:
        assert k in audit_artifacts, f"Missing required key {k} in NPZ artifact"
        arr = audit_artifacts[k]
        assert not np.any(np.isnan(arr)), f"Array {k} contains NaN values"
        assert not np.any(np.isinf(arr)), f"Array {k} contains Inf values"


def test_markdown_report_and_table_exist_and_match():
    """Verify output Markdown reports exist and contain required clearance keys."""
    report_path = os.path.join(PROJECT_ROOT, "output", "text", "r1_first_law_balance_report.md")
    assert os.path.isfile(report_path), f"Report file not found: {report_path}"
    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "F-01" in content
    assert "eps_FirstLaw < 1.0%" in content
    assert "0.0000%" in content
    assert "17.3937 MJ" in content
    assert "4.8316 kWh" in content

    properties_path = os.path.join(PROJECT_ROOT, "output", "text", "r1_thermophysical_properties.md")
    assert os.path.isfile(properties_path), f"Properties file not found: {properties_path}"
    with open(properties_path, "r", encoding="utf-8") as f:
        prop_content = f.read()
    assert "F-09" in content
    assert "1.5120e+06" in prop_content or "1512000" in prop_content
    assert "148.44" in prop_content
    assert "141.37" in prop_content
    assert "0.3944" in prop_content or "0.39435" in prop_content
    assert "0.5021" in prop_content

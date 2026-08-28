"""Tests for the DEADBAND constant in identify_phases().

Verifies that the deadband of 0.05 deg C/sample correctly:
  - Classifies slow thermal drift (|dT/dt| < 0.05) as "charge" when flow is ON.
  - Classifies true forced discharge (dT/dt << -0.05) as "discharge_forced".
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.explore_data import identify_phases


def test_small_negative_dTdt_is_charge():
    """A slight negative dT/dt (-0.0025 deg C/sample, within deadband)
    with flow ON must be classified as "charge", not "discharge_forced".

    This simulates thermal equilibration during steady-state hot-air
    charging where the tank asymptotically approaches the heater setpoint.
    """
    nt = 200
    n_sensors = 55

    # All interior sensors at a baseline temperature
    T_interior = np.zeros((nt, n_sensors), dtype=np.float64)

    # Put a slow ramp in col 0: 100 → 99.5 deg C.  With ~200 unique
    # values, col 0 is NOT classified as a setpoint, so the full
    # inlet_candidates = cols 0:5 is used and best_col_idx=0 maps
    # correctly to T_interior[:, 0].
    # dT/dt ≈ -0.5 / 200 = -0.0025 deg C/sample, well within the
    # 0.05 deg C/sample deadband.
    T_interior[:, 0] = np.linspace(100.0, 99.5, nt)

    # Flow ON for all timesteps (0.01 mA >> 1e-4 threshold)
    process_vars = np.zeros((nt, 5), dtype=np.float64)
    process_vars[:, 0] = 0.01

    phases, _ = identify_phases(T_interior, process_vars, window_length=15, polyorder=3)

    n_charge = int(np.sum(phases == "charge"))
    n_discharge = int(np.sum(phases == "discharge_forced"))
    n_standby = int(np.sum(phases == "standby"))

    # No samples should be discharge_forced because dT/dt ≈ -0.0025
    # is well within the ±0.05 deg C/sample deadband.
    assert n_discharge == 0, (
        f"Expected 0 discharge_forced samples, got {n_discharge}. "
        f"Phase counts: charge={n_charge}, discharge_forced={n_discharge}, "
        f"standby={n_standby}"
    )
    # All flow-ON samples should be "charge".
    assert n_charge == nt, (
        f"Expected all {nt} samples to be 'charge', got {n_charge}."
    )


def test_large_negative_dTdt_is_discharge():
    """A strong negative dT/dt (-0.1 deg C/sample, outside deadband)
    with flow ON must be classified as "discharge_forced".

    This simulates a real forced-discharge event where the blower
    pushes ambient air through the hot tank.
    """
    nt = 200
    n_sensors = 55

    # All interior sensors at a baseline temperature
    T_interior = np.zeros((nt, n_sensors), dtype=np.float64)

    # Put a fast ramp in col 0: 100 → 80 deg C.  With ~200 unique
    # values, col 0 is NOT classified as a setpoint, so the full
    # inlet_candidates = cols 0:5 is used and best_col_idx=0 maps
    # correctly to T_interior[:, 0].
    # dT/dt = -20 / 200 = -0.1 deg C/sample, well outside the
    # 0.05 deg C/sample deadband.
    T_interior[:, 0] = np.linspace(100.0, 80.0, nt)

    # Flow ON for all timesteps (0.01 mA >> 1e-4 threshold)
    process_vars = np.zeros((nt, 5), dtype=np.float64)
    process_vars[:, 0] = 0.01

    phases, _ = identify_phases(T_interior, process_vars, window_length=15, polyorder=3)

    n_discharge = int(np.sum(phases == "discharge_forced"))
    n_charge = int(np.sum(phases == "charge"))
    n_standby = int(np.sum(phases == "standby"))

    frac_discharge = n_discharge / nt

    # Because dT/dt = -0.1 < -0.05, the majority (≥ 80 %) of
    # flow-ON timesteps should be classified as "discharge_forced".
    # A pure linear ramp may produce edge artifacts from the SG filter,
    # so we allow a small fraction of charge/standby.
    assert frac_discharge >= 0.80, (
        f"Expected >= 80 % discharge_forced, got {100*frac_discharge:.1f} %. "
        f"Phase counts: charge={n_charge}, discharge_forced={n_discharge}, "
        f"standby={n_standby}"
    )


if __name__ == "__main__":
    tests = [
        ("small_negative_dTdt_is_charge", test_small_negative_dTdt_is_charge),
        ("large_negative_dTdt_is_discharge", test_large_negative_dTdt_is_discharge),
    ]

    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            test_fn()
            print(f"  PASS: {name}", flush=True)
            passed += 1
        except Exception as e:
            print(f"  FAIL: {name} — {e}", flush=True)
            failed += 1

    print(f"\nResults: {passed}/{passed + failed} passed", flush=True)
    sys.exit(0 if failed == 0 else 1)

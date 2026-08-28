"""Pytest suite for load_altayr module and area-weighted profile extraction.
"""
import os
import numpy as np
import pytest

from src.load_altayr import (
    load_experiment,
    extract_area_weighted_profile,
    _RING_WEIGHTS,
    _Z_AXIAL_GRID,
)

_DATA_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_DATA_ROOT, "Ensayos ALTAYR Colab Chile", "Ensayos sin relleno")
SMALL_FILE = os.path.join(_DATA_DIR, "20260126-101615-carga.txt")


def test_ring_weights_sum():
    """Verify that ring weights sum to exactly 1.0."""
    assert np.isclose(np.sum(_RING_WEIGHTS), 1.0, atol=1e-12)
    assert len(_RING_WEIGHTS) == 4
    assert np.allclose(_RING_WEIGHTS, [0.0400, 0.3200, 0.4864, 0.1536])


def test_ring_weights_exact_annular_areas():
    """Verify each ring weight equals its exact annular area fraction.

    Each w_i is recomputed INDEPENDENTLY as
    pi*(r_out^2 - r_in^2) / (pi * R^2) with R = 25 cm and membership
    boundaries {5, 15, 23} cm (decision D15 option b).
    """
    boundaries = [
        (0.0, 5.0),    # Ring 0: center core
        (5.0, 15.0),   # Ring 1: INT-MID
        (15.0, 23.0),  # Ring 2: INT-OUTER
        (23.0, 25.0),  # Ring 3: INT-WALL
    ]
    r_tank_cm = 25.0
    expected = np.array(
        [(np.pi * (r_out**2 - r_in**2)) / (np.pi * r_tank_cm**2) for r_in, r_out in boundaries],
        dtype=np.float64,
    )
    assert np.allclose(_RING_WEIGHTS, expected, atol=1e-12)
    assert abs(float(np.sum(_RING_WEIGHTS)) - 1.0) < 1e-12
    # Derived claims used in the report: outer zones 64%, mono-anillo 32%.
    assert np.isclose(expected[2] + expected[3], 0.6400, atol=1e-12)
    assert np.isclose(expected[1], 0.3200, atol=1e-12)


def test_extract_area_weighted_uniform():
    """Verify area-weighted extraction on uniform temperature field."""
    from src.load_altayr import coords_interior
    nt = 20
    T_uniform = np.full((nt, 55), 250.0, dtype=np.float64)
    T_w, z_grid = extract_area_weighted_profile(T_uniform, coords_interior)

    assert T_w.shape == (nt, 11)
    assert np.allclose(z_grid, _Z_AXIAL_GRID)
    assert np.allclose(T_w, 250.0)


def test_extract_area_weighted_analytical():
    """Verify exact ring weighting formula and NaN normalization."""
    from src.load_altayr import coords_interior
    nt = 5
    T_syn = np.full((nt, 55), np.nan, dtype=np.float64)

    # Level A0 (z=0): Ring 0 (r=0, col 0) = 300 C, Ring 1 (r=10, cols 1..4) = 100 C
    # Expected: (0.04*300 + 0.32*100) / (0.04 + 0.32) = (12 + 32) / 0.36 = 44 / 0.36 = 122.222222...
    T_syn[:, 0] = 300.0
    T_syn[:, 1:5] = 100.0
    expected_A0 = (0.0400 * 300.0 + 0.3200 * 100.0) / (0.0400 + 0.3200)

    # Level A2 (z=10): Ring 1 (r=10, col 10) = 50 C, Ring 2 (r=22, cols 12,14) = 80 C, Ring 3 (r=24.5, cols 11,13) = 120 C
    # Expected: (0.32*50 + 0.4864*80 + 0.1536*120) / (0.32 + 0.4864 + 0.1536)
    T_syn[:, 10] = 50.0
    T_syn[:, [12, 14]] = 80.0
    T_syn[:, [11, 13]] = 120.0
    expected_A2 = (0.3200 * 50.0 + 0.4864 * 80.0 + 0.1536 * 120.0) / (0.3200 + 0.4864 + 0.1536)

    T_w, z_grid = extract_area_weighted_profile(T_syn, coords_interior)
    assert np.allclose(T_w[:, 0], expected_A0)
    assert np.allclose(T_w[:, 2], expected_A2)
    assert np.all(np.isnan(T_w[:, 1]))
    assert np.all(np.isnan(T_w[:, 3:]))


def test_extract_area_weighted_real_data():
    """Verify extraction on real ALTAYR data file."""
    if not os.path.isfile(SMALL_FILE):
        pytest.skip(f"Data file not found: {SMALL_FILE}")

    data = load_experiment(SMALL_FILE, subsample=10, filter_errors=True)
    T_w, z_grid = extract_area_weighted_profile(data["T_interior"], data["coords_interior"])

    assert T_w.shape == (data["n_timesteps"], 11)
    assert np.allclose(z_grid, [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    assert np.all(np.isfinite(T_w))
    assert np.nanmin(T_w) > 5.0
    assert np.nanmax(T_w) < 750.0

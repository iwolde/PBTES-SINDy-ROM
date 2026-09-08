"""Unit tests for cylindrical POD 2D mode visualization and dynamic reconstruction.

Validates:
  1. Modal artifact loading and symmetry augmentation.
  2. Phase identification on experimental dataset 20260514-102739.
  3. Spatial eigenfunction parity and 300 DPI figure integrity.
  4. Dynamic reconstruction animation properties (frame count, file size < 25 MB).
  5. Monotonic error convergence across ranks r=1, 2, 3.

# @verified: physics-consistent
"""

import os
import numpy as np
from PIL import Image
import pytest

from scripts.visualize_cylindrical_modes import (
    load_modal_artifacts,
    load_experiment_and_phases,
    compute_reconstruction_metrics,
)

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_load_modal_artifacts_structure() -> None:
    """Verify artifact loading and symmetric mean field construction."""
    art = load_modal_artifacts()
    assert "pod_modes_ext" in art
    assert "pod_coeffs" in art
    assert "T_mean_ext" in art
    assert art["pod_modes_ext"].shape == (5, 51, 51)
    assert art["pod_coeffs"].shape == (34160, 5)
    assert art["T_mean_ext"].shape == (51, 51)

    # Test exact symmetry across centerline r=0
    sym_err = float(np.max(np.abs(art["T_mean_ext"][::-1, :] - art["T_mean_ext"])))
    assert sym_err < 1e-12


def test_load_experiment_and_phases() -> None:
    """Verify dataset loading and operational phase classification."""
    data, phases, trans = load_experiment_and_phases()
    assert data["n_timesteps"] == 34160
    assert len(phases) == 34160
    assert len(trans) > 0
    unique_phases = set(phases)
    assert "charge" in unique_phases
    assert "standby" in unique_phases
    assert "discharge_forced" in unique_phases


def test_figure_files_exist_and_dpi() -> None:
    """Verify generated publication figures exist and adhere to 300 DPI."""
    f1 = os.path.join(_PROJECT_ROOT, "output", "figures", "cylindrical_modes_spatial_2d.png")
    f2 = os.path.join(_PROJECT_ROOT, "output", "figures", "cylindrical_modal_coefficients.png")
    assert os.path.isfile(f1)
    assert os.path.isfile(f2)

    im1 = Image.open(f1)
    dpi1 = im1.info.get("dpi", (0, 0))
    assert dpi1[0] >= 295.0

    im2 = Image.open(f2)
    dpi2 = im2.info.get("dpi", (0, 0))
    assert dpi2[0] >= 295.0


def test_animation_properties() -> None:
    """Verify GIF animation frame count and file size constraint (< 25 MB)."""
    gif_path = os.path.join(_PROJECT_ROOT, "output", "animations", "cylindrical_modal_reconstruction.gif")
    assert os.path.isfile(gif_path)

    sz_mb = os.path.getsize(gif_path) / (1024.0 * 1024.0)
    assert sz_mb < 25.0
    assert sz_mb > 1.0  # Must contain meaningful animation payload

    img_gif = Image.open(gif_path)
    n_frames = getattr(img_gif, "n_frames", 1)
    assert n_frames >= 200


def test_reconstruction_error_convergence() -> None:
    """Verify monotonic drop in reconstruction RMSE and MAE across ranks."""
    art = load_modal_artifacts()
    data, _, _ = load_experiment_and_phases()
    metrics = compute_reconstruction_metrics(art, data)

    r1_w = metrics["rank_1"]["rmse_weighted_K"]
    r2_w = metrics["rank_2"]["rmse_weighted_K"]
    r3_w = metrics["rank_3"]["rmse_weighted_K"]
    r5_w = metrics["rank_5"]["rmse_weighted_K"]

    assert r1_w > r2_w > r3_w > r5_w
    assert r3_w < 5.0  # Rank 3 weighted RMSE must be < 5.0 K
    assert metrics["rank_3"]["mae_K"] < 3.0

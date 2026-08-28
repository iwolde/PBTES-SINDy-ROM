"""Single source of truth for 2D-pipeline error-reduction percentages (C1 follow-up).

Loads the frozen v2-oficial artifacts and prints exactly three WENDy con-relleno
error-reduction percentages, computed programmatically from loaded values:
  (a) vs 1D weighted PDE-SINDy v2 con RMSE_T
  (b) vs strong-form 2D Galerkin ROM con RMSE
  (c) vs modal r=1 POD-SINDy reference RMSE

All quantities are temperatures in Kelvin-equivalent deg C differences; the
reductions are dimensionless percentages.

Provenance note: no .npz artifact stores the modal r=1 reference; the
authoritative numeric source is output/text/r1_refine_con_relleno_report.md
(RMSE_sim = 47.0818 deg C, Refined column, r = 1), which paper/draft.tex rounds
to 47.1 K.
"""

import os
import re
import sys
from glob import glob

import numpy as np

PROJECT_ROOT = r"C:\Projects\SINDy"
DATA_DIR = os.path.join(PROJECT_ROOT, "output", "data")
TEXT_DIR = os.path.join(PROJECT_ROOT, "output", "text")

MODAL_R1_RMSE = 47.1  # Fallback provenance: paper/draft.tex line 420/798 (rounded report value)

# Displayed-input variant: rounded values exactly as displayed in paper/draft.tex
# (Tabla 8 / Section 6.3 bullets); reductions below quantify the claims a reader
# would recompute from the printed table cells alone.
WENDY_CON_DISPLAYED = 44.24
STRONG_CON_DISPLAYED = 55.48
ONE_D_CON_DISPLAYED = 80.71
MODAL_R1_DISPLAYED = 47.1


def load_artifact(path: str) -> dict[str, np.ndarray]:
    """Load a .npz archive and print its key listing for traceability.

    Parameters
    ----------
    path : str
        Absolute path to the .npz archive.

    Returns
    -------
    dict of str to np.ndarray
        Mapping of key names to loaded arrays.

    Raises
    ------
    FileNotFoundError
        If the artifact does not exist on disk.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required artifact missing: {path}")
    data = dict(np.load(path, allow_pickle=True))
    print(f"Loaded {os.path.basename(path)} ({len(data)} keys)")
    return data


def resolve_modal_r1_rmse() -> tuple[float, str]:
    """Resolve the authoritative modal r=1 reference RMSE deterministically.

    Priority order: (1) refined-modal .npz artifacts under output/data,
    (2) parse the Refined RMSE_sim row of r1_refine_con_relleno_report.md,
    (3) module constant MODAL_R1_RMSE. The first path yielding a finite value in
    a physically plausible band (30-70 K) wins; the chosen path is reported.

    Returns
    -------
    tuple of (float, str)
        Reference RMSE [deg C] and a provenance description string.
    """
    for npz_path in sorted(glob(os.path.join(DATA_DIR, "*r1*refine*.npz"))):
        data = np.load(npz_path, allow_pickle=True)
        if "rmse_sim" in data.files:
            val = float(data["rmse_sim"])
            if np.isfinite(val) and 30.0 < val < 70.0:
                return val, f"npz:{os.path.basename(npz_path)}:rmse_sim"
    report_path = os.path.join(TEXT_DIR, "r1_refine_con_relleno_report.md")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            text = f.read()
        match = re.search(r"^\|\s*RMSE_sim[^\n]*$", text, flags=re.MULTILINE)
        if match is not None:
            values = [float(v) for v in re.findall(r"\d+\.\d+", match.group(0))]
            refined = values[-1] if values else float("nan")
            if np.isfinite(refined) and 30.0 < refined < 70.0:
                return refined, "report:r1_refine_con_relleno_report.md:RMSE_sim(Refined)"
    return MODAL_R1_RMSE, "constant:MODAL_R1_RMSE (draft.tex rounded value)"


def reduction_pct(reference: float, achieved: float) -> float:
    """Compute percentage error reduction of ``achieved`` relative to ``reference``.

    Parameters
    ----------
    reference : float
        Baseline RMSE [K] (larger-or-equal magnitude expected).
    achieved : float
        Candidate RMSE [K].

    Returns
    -------
    float
        (reference - achieved) / reference * 100, in percent.
    """
    return (reference - achieved) / reference * 100.0


def print_displayed_variant() -> None:
    """Print the three reductions recomputed from rounded displayed table values.

    The manuscript quotes reductions derived from the displayed (rounded)
    Tabla 8 cells rather than full-precision artifacts; this variant makes
    those exact numbers traceable to a printed script output.

    Returns
    -------
    None
        Results are printed to stdout, labeled ``displayed-input variant``.
    """
    red_1d = reduction_pct(ONE_D_CON_DISPLAYED, WENDY_CON_DISPLAYED)
    red_strong = reduction_pct(STRONG_CON_DISPLAYED, WENDY_CON_DISPLAYED)
    red_modal = reduction_pct(MODAL_R1_DISPLAYED, WENDY_CON_DISPLAYED)
    print("--- displayed-input variant (rounded table values) ---")
    print(f"WENDy con ({WENDY_CON_DISPLAYED:.2f} K) vs 1D weighted v2 con "
          f"({ONE_D_CON_DISPLAYED:.2f} K): reduction = {red_1d:.1f}%")
    print(f"WENDy con ({WENDY_CON_DISPLAYED:.2f} K) vs strong-form 2D con "
          f"({STRONG_CON_DISPLAYED:.2f} K): reduction = {red_strong:.1f}%")
    print(f"WENDy con ({WENDY_CON_DISPLAYED:.2f} K) vs modal r=1 reference "
          f"({MODAL_R1_DISPLAYED:.2f} K): reduction = {red_modal:.1f}%")


def main() -> None:
    """Print the three canonical error-reduction percentages and exit 0."""
    wendy = load_artifact(os.path.join(DATA_DIR, "wendy_2d_models.npz"))
    galerkin = load_artifact(os.path.join(DATA_DIR, "galerkin_rom_2d_models.npz"))
    w1d_con = load_artifact(os.path.join(DATA_DIR, "pde_sindy_weighted_con_relleno_model.npz"))
    w1d_sin = load_artifact(os.path.join(DATA_DIR, "pde_sindy_weighted_sin_relleno_model.npz"))

    rmse_wendy_con = float(wendy["con_relleno_rmse_rom"])
    rmse_1d_con = float(w1d_con["RMSE_T"])
    rmse_1d_sin = float(w1d_sin["RMSE_T"])
    rmse_strong_con = float(galerkin["con_relleno_rmse_rom"])
    modal_r1, prov = resolve_modal_r1_rmse()

    red_1d = reduction_pct(rmse_1d_con, rmse_wendy_con)
    red_strong = reduction_pct(rmse_strong_con, rmse_wendy_con)
    red_modal = reduction_pct(modal_r1, rmse_wendy_con)

    print(f"Reference check: 1D weighted v2 con = {rmse_1d_con:.2f} K, "
          f"sin = {rmse_1d_sin:.2f} K | strong-form con = {rmse_strong_con:.2f} K")
    print(f"Modal r=1 reference = {modal_r1:.4f} K (source: {prov})")
    print(f"WENDy con vs 1D weighted v2 con ({rmse_1d_con:.2f} K): reduction = {red_1d:.1f}%")
    print(f"WENDy con vs strong-form 2D con ({rmse_strong_con:.2f} K): reduction = {red_strong:.1f}%")
    print(f"WENDy con vs modal r=1 reference ({modal_r1:.2f} K): reduction = {red_modal:.1f}%")
    print_displayed_variant()
    sys.exit(0)


if __name__ == "__main__":
    main()

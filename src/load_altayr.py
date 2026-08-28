"""ALTAYR experimental data loader.

Handles tab-separated text files with comma-decimal European format,
produced by the ALTAYR PBTES data acquisition system at PSA-CIEMAT.

Sensor layout (definitive, per Figures 1-3 and PSA email, 2026-08-06):
  - 55 interior K-type thermocouples   (data cols  0–54)
  - 50 surface T-type thermocouples     (data cols 55–104)
  -  5 process variables               (data cols 105–109, only col 105 is valid)

Error filtering replaces values to NaN when:
  - |val| > 1e10 (DAC overflow sentinel)
  - val < 5 deg C (sensor faults, cold bias, DAC saturation)
  - val > 750 deg C (corrupted high readings, physically impossible)
"""
import os
import sys

import numpy as np

__all__ = [
    "load_experiment",
    "extract_area_weighted_profile",
    "coords_interior",
    "coords_surface",
]


# =============================================================================
# Module-level constants
# =============================================================================

N_INTERIOR_SENSORS = 55       # K-type, data cols 0-54, canal IDs 1001-2015
N_SURFACE_SENSORS = 50        # T-type, data cols 55-104, canal IDs B10-B59
N_PROCESS_VARIABLES = 5       # data cols 105-109 (only col 105 is valid mass flow)
N_TOTAL_DATA_COLS = N_INTERIOR_SENSORS + N_SURFACE_SENSORS + N_PROCESS_VARIABLES  # 110

TANK_RADIUS_CM = 25.0         # inner tank radius
BED_HEIGHT_CM = 50.0          # approximate, z=0 at top (A0), z=50 at bottom (A10)

# Thresholds for error-value detection in temperature columns
ERROR_MAGNITUDE_THRESHOLD = 1.0e10   # DAC overflow sentinel (~9.9e37) -> NaN
ERROR_TEMPERATURE_MIN = 5.0           # Values < 5 deg C -> NaN (sensor faults, per full-dataset audit)
ERROR_TEMPERATURE_MAX = 750.0         # Values > 750 deg C -> NaN (physically impossible for ALTAYR)


# =============================================================================
# Interior sensor coordinates (hardcoded from Figure 3 definitive table)
# =============================================================================

data_col_int = np.array([
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,
   10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
   20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
   30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
   40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
   50, 51, 52, 53, 54,
])

canal_id_int = np.array([
    "SP1001", "1002", "1003", "1004", "1005",
    "1006", "1007", "1008", "1009", "1010",
    "1011", "1012", "1013", "1014", "1015",
    "1016", "1017", "1018", "1019", "1020",
    "1021", "1022", "1023", "1024", "1025",
    "1026", "1027", "1028", "1029", "1030",
    "1031", "1032", "1033", "1034", "1035",
    "1036", "1037", "1038", "1039", "1040",
    "2001", "2002", "2003", "2004", "2005",
    "2006", "2007", "2008", "2009", "2010",
    "2011", "2012", "2013", "2014", "2015",
])

level_int = np.array([
    "A0", "A0", "A0", "A0", "A0",
    "A1", "A1", "A1", "A1", "A1",
    "A2", "A2", "A2", "A2", "A2",
    "A3", "A3", "A3", "A3", "A3",
    "A4", "A4", "A4", "A4", "A4",
    "A5", "A5", "A5", "A5", "A5",
    "A6", "A6", "A6", "A6", "A6",
    "A7", "A7", "A7", "A7", "A7",
    "A8", "A8", "A8", "A8", "A8",
    "A9", "A9", "A9", "A9", "A9",
    "A10", "A10", "A10", "A10", "A10",
])

z_cm_int = np.array([
     0,  0,  0,  0,  0,
     5,  5,  5,  5,  5,
    10, 10, 10, 10, 10,
    15, 15, 15, 15, 15,
    20, 20, 20, 20, 20,
    25, 25, 25, 25, 25,
    30, 30, 30, 30, 30,
    35, 35, 35, 35, 35,
    40, 40, 40, 40, 40,
    45, 45, 45, 45, 45,
    50, 50, 50, 50, 50,
], dtype=np.float64)

r_cm_int = np.array([
    0.0, 10.0, 10.0, 10.0, 10.0,
    1.0, 10.0, 10.0, 10.0, 10.0,
   10.0, 24.5, 22.0, 24.5, 22.0,
    1.0, 10.0, 10.0, 10.0, 10.0,
   10.0, 24.5, 22.0, 24.5, 22.0,
    1.0, 10.0, 10.0, 10.0, 10.0,
   10.0, 24.5, 22.0, 24.5, 22.0,
    1.0, 10.0, 10.0, 10.0, 10.0,
   10.0, 24.5, 22.0, 24.5, 22.0,
    1.0, 10.0, 10.0, 10.0, 10.0,
   10.0, 24.5, 22.0, 24.5, 22.0,
], dtype=np.float64)

depth_cm_int = np.array([
   25.0, 15.0, 15.0, 15.0, 15.0,
   24.0, 15.0, 15.0, 15.0, 15.0,
   15.0,  0.5,  3.0,  0.5,  3.0,
   24.0, 15.0, 15.0, 15.0, 15.0,
   15.0,  0.5,  3.0,  0.5,  3.0,
   24.0, 15.0, 15.0, 15.0, 15.0,
   15.0,  0.5,  3.0,  0.5,  3.0,
   24.0, 15.0, 15.0, 15.0, 15.0,
   15.0,  0.5,  3.0,  0.5,  3.0,
   24.0, 15.0, 15.0, 15.0, 15.0,
   15.0,  0.5,  3.0,  0.5,  3.0,
], dtype=np.float64)

b_col_int = np.array([
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
    "B1", "B2", "B3", "B4", "B5",
])

group_int = np.array([
    "INT-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-NEAR-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-MID",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-MID",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-MID",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-MID",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-CENTER",
    "INT-MID", "INT-MID", "INT-MID", "INT-MID",
    "INT-MID",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
    "INT-NEAR-WALL-INNER", "INT-NEAR-WALL-OUTER",
])

coords_interior = {  # type: dict[str, np.ndarray]
    "data_col": data_col_int,        # 0..54
    "canal_id": canal_id_int,        # strings
    "level":    level_int,           # strings "A0".."A10"
    "z_cm":     z_cm_int,            # float, 0..50
    "r_cm":     r_cm_int,            # float, 0..24.5
    "depth_cm": depth_cm_int,        # float, 0.5..25
    "b_col":    b_col_int,           # strings "B1".."B5"
    "group":    group_int,           # strings
}


# =============================================================================
# Surface sensor coordinates (computed programmatically)
# =============================================================================

_SURFACE_GROUPS = [
    # (group_name,       first_psa_id, start_data_col, angle_deg)
    ("front-center", "B1",  55,   0.0),
    ("front-left",   "B2",  65,  72.0),
    ("back-right",   "B3",  75, 144.0),
    ("back-left",    "B4",  85, 216.0),
    ("front-right",  "B5",  95, 288.0),
]

_Z_LEVELS_SURFACE = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45], dtype=np.float64)
_N_LEVELS_SURFACE = len(_Z_LEVELS_SURFACE)  # 10

_data_col_surf: list[int] = []
_canal_id_surf: list[str] = []
_column_group_surf: list[str] = []
_level_index_surf: list[int] = []
_z_cm_surf: list[float] = []
_angle_deg_surf: list[float] = []

for _group_name, _psa_prefix, _start_col, _angle in _SURFACE_GROUPS:
    for _li, _z in enumerate(_Z_LEVELS_SURFACE):
        _data_col_surf.append(_start_col + _li)
        _canal_id_surf.append(f"{_psa_prefix}{10 + _li}")
        _column_group_surf.append(_group_name)
        _level_index_surf.append(_li)
        _z_cm_surf.append(_z)
        _angle_deg_surf.append(_angle)

# NOTE: angle_deg values are APPROXIMATE. The exact angular positions of
# surface sensors are not confirmed — see sensor_layout_reference.txt gap #3.
# The grouping (front-left, front-center, etc.) uses 72-degree spacing,
# but the absolute reference angle is unknown.

coords_surface: dict[str, np.ndarray] = {
    "data_col":     np.array(_data_col_surf, dtype=np.int64),      # 55..104
    "canal_id":     np.array(_canal_id_surf),                      # "B10".."B59"
    "column_group": np.array(_column_group_surf),                   # group names
    "level_index":  np.array(_level_index_surf, dtype=np.int64),   # 0..9
    "z_cm":         np.array(_z_cm_surf, dtype=np.float64),        # 0..45
    "r_cm":         np.full(N_SURFACE_SENSORS, TANK_RADIUS_CM, dtype=np.float64),
    "angle_deg":    np.array(_angle_deg_surf, dtype=np.float64),   # 0..288
    "depth_cm":     np.zeros(N_SURFACE_SENSORS, dtype=np.float64), # bonded to outer shell
}


# =============================================================================
# Public API
# =============================================================================

def load_experiment(
    filepath: str,
    subsample: int = 1,
    filter_errors: bool = True,
) -> dict:
    """Load and parse an ALTAYR experimental data file.

    Reads a tab-separated text file with European (comma) decimal format.
    The file has a leading empty column (tab at start of each line) followed
    by 110 data columns:

        - Columns 0-54:   55 interior K-type thermocouples
        - Columns 55-104: 50 surface T-type thermocouples
        - Columns 105-109: 5 process variables (only col 105 is valid)

    Parameters
    ----------
    filepath : str
        Path to the experimental data ``.txt`` file.
    subsample : int
        Keep every Nth row (1 = keep all). Useful for reducing memory
        footprint on very large files.
    filter_errors : bool
        If True, replace known error values in temperature columns with NaN.
        Error conditions: |val| > 1e10 (DAC overflow), val < 5 deg C (sensor
        faults/cold bias), val > 750 deg C (corrupted high readings). Process
        variables are not filtered.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``T_interior`` : ndarray, shape (nt, 55)
            Interior K-type thermocouple data [deg C]. May contain NaN in
            columns with known sensor faults, and from the [5, 750] deg C
            valid-range filter.
        - ``T_surface`` : ndarray, shape (nt, 50)
            Surface T-type thermocouple data [deg C]. May contain NaN.
        - ``process_vars`` : ndarray, shape (nt, 5)
            Raw process variable readings (mA etc.). Never filtered.
        - ``mass_flow_kg_h`` : ndarray, shape (nt,)
            Air mass flow rate [kg/h], derived from process_vars[:, 0]
            (data column 105) using the PSA linear conversion.
        - ``coords_interior`` : dict of ndarray
            Coordinate arrays for interior sensors (55 elements each).
        - ``coords_surface`` : dict of ndarray
            Coordinate arrays for surface sensors (50 elements each).
        - ``T_interior_mean`` : ndarray, shape (55,)
            Nanmean of T_interior along the time axis.
        - ``T_surface_mean`` : ndarray, shape (50,)
            Nanmean of T_surface along the time axis.
        - ``n_timesteps`` : int
            Number of time rows after subsampling.
        - ``n_interior`` : int
            Always 55.
        - ``n_surface`` : int
            Always 50.
        - ``filepath`` : str
            Original filepath argument.
        - ``is_setpoint_ambiguous`` : bool
            Always True. Data column 0 (SP1001, r=0, level A0) may record
            the temperature setpoint rather than a measured temperature.

    Raises
    ------
    FileNotFoundError
        If the file does not exist or is empty (0 bytes).
    """
    # Step 1 — File validation
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Experiment file not found: {filepath}")
    if os.path.getsize(filepath) == 0:
        raise FileNotFoundError(f"Experiment file is empty (0 bytes): {filepath}")

    # Step 2 — Parse the file line by line
    T_int_rows: list[list[float]] = []
    T_surf_rows: list[list[float]] = []
    P_rows: list[list[float]] = []

    with open(filepath, "r", encoding="utf-8") as fh:
        for line_idx, line in enumerate(fh):
            if line_idx % subsample != 0:
                continue

            line = line.rstrip("\n\r")
            parts = line.split("\t")

            # parts[0] is the empty string from the leading tab.
            # Data occupies parts[1] through parts[110] inclusive.
            try:
                int_row = _parse_numeric_fields(parts, 1, 1 + N_INTERIOR_SENSORS)
                surf_row = _parse_numeric_fields(
                    parts, 1 + N_INTERIOR_SENSORS,
                    1 + N_INTERIOR_SENSORS + N_SURFACE_SENSORS,
                )
                proc_row = _parse_numeric_fields(
                    parts, 1 + N_INTERIOR_SENSORS + N_SURFACE_SENSORS,
                    1 + N_TOTAL_DATA_COLS,
                )
            except ValueError:
                print(
                    f"WARNING: skipping line {line_idx + 1} — float conversion failed",
                    file=sys.stderr,
                )
                continue

            T_int_rows.append(int_row)
            T_surf_rows.append(surf_row)
            P_rows.append(proc_row)

    T_interior_raw = np.array(T_int_rows, dtype=np.float64)    # (nt, 55)
    T_surface_raw = np.array(T_surf_rows, dtype=np.float64)    # (nt, 50)
    process_vars = np.array(P_rows, dtype=np.float64)          # (nt, 5)
    nt = T_interior_raw.shape[0]

    # Step 3 — Error filtering (temperature data only, independently per array)
    if filter_errors and nt > 0:
        # Interior sensors
        for c in range(T_interior_raw.shape[1]):
            col_data = T_interior_raw[:, c]
            bad_mask = (
                (np.abs(col_data) > ERROR_MAGNITUDE_THRESHOLD)   # 1e10 -> catches 9.9e37 DAC overflow
                | (col_data < ERROR_TEMPERATURE_MIN)              # < 5 deg C -> sensor fault artifacts
                | (col_data > ERROR_TEMPERATURE_MAX)              # > 750 deg C -> corrupted high readings
            )
            n_bad = int(np.sum(bad_mask))
            if n_bad > 0:
                T_interior_raw[bad_mask, c] = np.nan
                print(
                    f"Column {c}: {n_bad} error values replaced with NaN",
                    file=sys.stderr,
                )

        # Surface sensors (absolute column indices: c + N_INTERIOR_SENSORS)
        for c in range(T_surface_raw.shape[1]):
            col_data = T_surface_raw[:, c]
            bad_mask = (
                (np.abs(col_data) > ERROR_MAGNITUDE_THRESHOLD)   # 1e10 -> catches 9.9e37 DAC overflow
                | (col_data < ERROR_TEMPERATURE_MIN)              # < 5 deg C -> sensor fault artifacts
                | (col_data > ERROR_TEMPERATURE_MAX)              # > 750 deg C -> corrupted high readings
            )
            n_bad = int(np.sum(bad_mask))
            if n_bad > 0:
                T_surface_raw[bad_mask, c] = np.nan
                abs_col = c + N_INTERIOR_SENSORS
                print(
                    f"Column {abs_col}: {n_bad} error values replaced with NaN",
                    file=sys.stderr,
                )

    # Step 4 — Compute means
    T_interior_mean = _nanmean_safe(T_interior_raw, axis=0)  # (55,)
    T_surface_mean = _nanmean_safe(T_surface_raw, axis=0)    # (50,)

    # Step 5 — Mass flow conversion (col 105 = process_vars[:, 0])
    mass_flow_kg_h = 10000.0 * process_vars[:, 0] - 40.0  # (nt,)

    # Step 6 — Build return dictionary
    return {
        "T_interior": T_interior_raw,
        "T_surface": T_surface_raw,
        "process_vars": process_vars,
        "mass_flow_kg_h": mass_flow_kg_h,
        "coords_interior": coords_interior,
        "coords_surface": coords_surface,
        "T_interior_mean": T_interior_mean,
        "T_surface_mean": T_surface_mean,
        "n_timesteps": nt,
        "n_interior": N_INTERIOR_SENSORS,
        "n_surface": N_SURFACE_SENSORS,
        "filepath": filepath,
        "is_setpoint_ambiguous": True,
    }


_Z_AXIAL_GRID = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.float64)
_RING_WEIGHTS = np.array([0.0400, 0.3200, 0.4864, 0.1536], dtype=np.float64)


def extract_area_weighted_profile(
    T_interior: np.ndarray,
    coords_interior: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract cross-sectional area-weighted 1D axial temperature profile.

    Computes the area-weighted cross-sectional average temperature <T>(z, t)
    across all 11 axial levels (z = 0, 5, ..., 50 cm) using 4 concentric rings
    with exact annular areas (tank radius R = 25 cm, A_tot = 625*pi cm^2):
      - Ring 0 (Center, r <= 5.0 cm): w_0 = pi*5^2 / (pi*25^2) = 25/625 = 0.0400 (4.00%)
      - Ring 1 (INT-MID, 5.0 < r <= 15.0 cm): w_1 = pi*(15^2-5^2)/A_tot
            = 200/625 = 0.3200 (32.00%)
      - Ring 2 (INT-OUTER, 15.0 < r <= 23.0 cm): w_2 = pi*(23^2-15^2)/A_tot
            = 304/625 = 0.4864 (48.64%), area 304*pi cm^2
      - Ring 3 (INT-WALL, 23.0 < r <= 25.0 cm): w_3 = pi*(25^2-23^2)/A_tot
            = 96/625 = 0.1536 (15.36%), area 96*pi cm^2

    Parameters
    ----------
    T_interior : np.ndarray, shape (nt, 55)
        Interior temperature array from ``load_experiment``.
    coords_interior : dict
        Coordinate dictionary with keys ``r_cm`` and ``z_cm``.

    Returns
    -------
    T_weighted : np.ndarray, shape (nt, 11)
        Area-weighted axial temperature profile <T>(z, t) [deg C].
    z_cm : np.ndarray, shape (11,)
        Axial coordinates [0, 5, ..., 50] cm.
    """
    T_int = np.asarray(T_interior, dtype=np.float64)
    r_cm = np.asarray(coords_interior["r_cm"], dtype=np.float64)
    z_cm_all = np.asarray(coords_interior["z_cm"], dtype=np.float64)

    nt = T_int.shape[0]
    z_grid = _Z_AXIAL_GRID.copy()
    nz = len(z_grid)
    T_weighted = np.full((nt, nz), np.nan, dtype=np.float64)

    ring_masks_r = [
        r_cm <= 5.0,
        (r_cm > 5.0) & (r_cm <= 15.0),
        (r_cm > 15.0) & (r_cm <= 23.0),
        r_cm > 23.0,
    ]

    for k, z_val in enumerate(z_grid):
        mask_z = np.abs(z_cm_all - z_val) < 0.5
        T_rings = np.full((nt, 4), np.nan, dtype=np.float64)

        for i, mask_r in enumerate(ring_masks_r):
            cols = np.flatnonzero(mask_z & mask_r)
            if cols.size > 0:
                with np.errstate(all="ignore"):
                    T_rings[:, i] = np.nanmean(T_int[:, cols], axis=1)

        valid = ~np.isnan(T_rings)
        weights_valid = valid * _RING_WEIGHTS[np.newaxis, :]
        w_sum = np.sum(weights_valid, axis=1)

        T_safe = np.nan_to_num(T_rings, nan=0.0)
        weighted_sum = np.sum(weights_valid * T_safe, axis=1)

        has_valid = w_sum > 0.0
        T_weighted[has_valid, k] = weighted_sum[has_valid] / w_sum[has_valid]

    return T_weighted, z_grid


# =============================================================================
# Private helpers
# =============================================================================

def _parse_numeric_fields(
    parts: list[str],
    start: int,
    end: int,
) -> list[float]:
    """Convert a slice of tab-split string fields to floats.

    Handles European comma decimal (e.g. ``"14,274000"`` -> 14.274).

    Parameters
    ----------
    parts : list of str
        Result of ``line.split("\\t")``.
    start : int
        Start index (inclusive).
    end : int
        End index (exclusive).

    Returns
    -------
    list of float
        Parsed values.

    Raises
    ------
    ValueError
        If any field cannot be converted.
    """
    values: list[float] = []
    for i in range(start, end):
        val_str = parts[i].replace(",", ".")
        values.append(float(val_str))
    return values


def _nanmean_safe(a: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute nanmean, falling back to NaN for all-NaN slices.

    ``np.nanmean`` with ``all-NaN`` slices raises a warning and returns NaN
    by default in recent NumPy versions.  This wrapper suppresses the
    ``All-NaN`` runtime warning explicitly for clarity.
    """
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=axis)


# =============================================================================
# Module guard
# =============================================================================

if __name__ == "__main__":
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filepath = os.path.join(
        _proj_root,
        "Ensayos ALTAYR Colab Chile",
        "Ensayos sin relleno",
        "20260126-101615-carga.txt",
    )
    data = load_experiment(filepath)
    print(f"T_interior shape: {data['T_interior'].shape}")
    print(f"T_surface shape:  {data['T_surface'].shape}")
    print(f"process_vars shape: {data['process_vars'].shape}")
    print(
        f"mass_flow_kg_h: min={data['mass_flow_kg_h'].min():.2f}, "
        f"max={data['mass_flow_kg_h'].max():.2f}"
    )
    print(f"n_interior: {data['n_interior']}, n_surface: {data['n_surface']}")
    print(f"is_setpoint_ambiguous: {data['is_setpoint_ambiguous']}")
    print(f"n_timesteps: {data['n_timesteps']}")

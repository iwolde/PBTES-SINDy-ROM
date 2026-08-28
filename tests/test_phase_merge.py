"""Tests for _merge_short_blocks() in explore_data.py."""
import sys
import os

# Ensure src/ is on the path for import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.explore_data import _merge_short_blocks


def test_synthetic_short_blocks():
    """Two short 'charge' blocks among longer blocks — both merge correctly."""
    phases = np.array(
        ["charge"] * 5
        + ["standby"] * 95
        + ["charge"] * 5
        + ["discharge_forced"] * 95,
        dtype="<U16",
    )
    result = _merge_short_blocks(phases, min_duration=60)

    # First short "charge" (5 samples at start) merges into "standby" (next)
    assert np.all(result[0:5] == "standby"), (
        f"Expected first 5 → 'standby', got {set(result[0:5])}"
    )

    # Middle short "charge" (5 samples, both neighbors equal length 95)
    # → merges into left (earlier) neighbor = "standby"
    assert np.all(result[100:105] == "standby"), (
        f"Expected 100:105 → 'standby', got {set(result[100:105])}"
    )

    # Overall: indices 0-105 all "standby", 105-200 all "discharge_forced"
    assert np.all(result[0:105] == "standby"), "0:105 not all standby"
    assert np.all(result[105:200] == "discharge_forced"), "105:200 not all discharge_forced"


def test_no_short_blocks():
    """All blocks >= min_duration → no changes."""
    phases = np.array(
        ["charge"] * 80 + ["standby"] * 70 + ["discharge_forced"] * 90,
        dtype="<U16",
    )
    result = _merge_short_blocks(phases, min_duration=60)
    assert np.array_equal(result, phases), "Should be identical when no short blocks"


def test_all_short_blocks():
    """Alternating short blocks all merge → single-phase array."""
    n = 200
    phases = np.empty(n, dtype="<U16")
    for i in range(n):
        phases[i] = "charge" if (i // 5) % 2 == 0 else "standby"

    result = _merge_short_blocks(phases, min_duration=60)

    # After merging all short blocks, should collapse to a single phase
    unique = set(result)
    assert len(unique) == 1, (
        f"Expected 1 phase after merging all short blocks, got {len(unique)}: {unique}"
    )


def test_end_block_short():
    """Short block at end of array merges into previous neighbor."""
    phases = np.array(
        ["standby"] * 80 + ["discharge_forced"] * 5,
        dtype="<U16",
    )
    result = _merge_short_blocks(phases, min_duration=60)

    # The last 5 "discharge_forced" should merge into "standby"
    assert np.all(result[-5:] == "standby"), (
        f"Expected last 5 → 'standby', got {set(result[-5:])}"
    )
    assert np.all(result == "standby"), "Entire array should be standby"


if __name__ == "__main__":
    tests = [
        ("synthetic_short_blocks", test_synthetic_short_blocks),
        ("no_short_blocks", test_no_short_blocks),
        ("all_short_blocks", test_all_short_blocks),
        ("end_block_short", test_end_block_short),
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

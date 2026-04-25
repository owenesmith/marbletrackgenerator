"""Tests for the explicit banking profile (paths/banking.py)."""
import math

import numpy as np
import pytest

from marble_track.paths.banking import (
    MERGE_STRAIGHT_THRESHOLD_MM,
    compute_banking_profile,
    smootherstep,
)


def _lookup(profile: np.ndarray, s: float) -> float:
    return float(np.interp(s, profile[:, 0], profile[:, 1]))


def test_smootherstep_fixed_endpoints_and_zero_derivative():
    assert smootherstep(0.0) == pytest.approx(0.0)
    assert smootherstep(1.0) == pytest.approx(1.0)
    # Numerical first derivative at 0 and 1 should be near zero.
    eps = 1e-4
    d0 = (smootherstep(eps) - smootherstep(0.0)) / eps
    d1 = (smootherstep(1.0) - smootherstep(1.0 - eps)) / eps
    assert abs(d0) < 1e-2
    assert abs(d1) < 1e-2


def test_banking_profile_is_c1_continuous():
    """Sample at 1 mm, numerical first derivative must be bounded and spike-free."""
    arcs = [
        {"s_a": 500.0, "s_b": 600.0, "target_bank_deg": 30.0, "runoff_length": 200.0},
    ]
    total = 1200.0
    profile = compute_banking_profile(arcs, total, table_spacing=1.0)
    banks = profile[:, 1]
    diffs = np.abs(np.diff(banks))
    # Peak smootherstep derivative is 1.875 × average. For a 30° ramp over 200 mm:
    # average |dθ/ds| = 30/200 = 0.15 °/mm; peak ≈ 0.28 °/mm. Allow headroom.
    assert diffs.max() < 0.5, f"max |Δbank|/mm = {diffs.max():.3f}° too steep"


def test_banking_reaches_target_on_arcs():
    arcs = [
        {"s_a": 400.0, "s_b": 500.0, "target_bank_deg": +22.5, "runoff_length": 200.0},
        {"s_a": 900.0, "s_b": 1000.0, "target_bank_deg": -18.0, "runoff_length": 200.0},
    ]
    total = 1400.0
    profile = compute_banking_profile(arcs, total, table_spacing=1.0)
    # Midpoint of each arc must equal its target exactly (to within 0.1°).
    assert _lookup(profile, 450.0) == pytest.approx(22.5, abs=0.1)
    assert _lookup(profile, 950.0) == pytest.approx(-18.0, abs=0.1)


def test_banking_is_zero_on_long_straights():
    """At least 2 × runoff_length from the nearest arc, bank must be 0."""
    arcs = [
        {"s_a": 800.0, "s_b": 900.0, "target_bank_deg": 25.0, "runoff_length": 150.0},
    ]
    total = 2000.0
    profile = compute_banking_profile(arcs, total, table_spacing=1.0)
    # 2 × runoff = 300 mm. So s <= 500 mm or s >= 1200 mm are safely flat.
    for s in (0.0, 100.0, 300.0, 500.0):
        assert _lookup(profile, s) == pytest.approx(0.0, abs=1e-6)
    for s in (1200.0, 1500.0, 1800.0, total):
        assert _lookup(profile, s) == pytest.approx(0.0, abs=1e-6)


def test_adjacent_arcs_short_gap_merges_without_zero_crossing():
    """Two arcs separated by < MERGE_STRAIGHT_THRESHOLD_MM merge into a single
    θ_1 → θ_2 smootherstep — no plateau or crossing through zero between them."""
    gap = MERGE_STRAIGHT_THRESHOLD_MM - 10  # 40 mm, below threshold
    theta_1 = +18.0
    theta_2 = -18.0  # opposite sign → S-curve
    s_b = 400.0
    s_a = s_b + gap
    arcs = [
        {"s_a": 300.0, "s_b": s_b, "target_bank_deg": theta_1, "runoff_length": 200.0},
        {"s_a": s_a, "s_b": s_a + 100.0, "target_bank_deg": theta_2, "runoff_length": 200.0},
    ]
    total = 900.0
    profile = compute_banking_profile(arcs, total, table_spacing=0.5)
    # At s=s_b+gap/2 (midpoint of merged gap), bank is the smootherstep midpoint
    # between theta_1 and theta_2, which for opposite-sign equal magnitudes is 0.
    mid = s_b + gap / 2
    bank_mid = _lookup(profile, mid)
    assert bank_mid == pytest.approx(0.0, abs=0.5)
    # But the profile must be STRICTLY monotonic across the gap — never
    # plateauing at zero. Any three consecutive samples in the gap must have
    # strictly decreasing values.
    gap_samples = profile[(profile[:, 0] >= s_b) & (profile[:, 0] <= s_a), 1]
    deltas = np.diff(gap_samples)
    assert (deltas <= 1e-6).all(), "bank profile not monotonic across merged gap"
    assert (deltas < 0).sum() >= len(deltas) - 2, "too many flat points — looks like a zero plateau"


def test_adjacent_arcs_overlap_clips_runoffs():
    """Two arcs closer than 2 × L_runoff: each side of the straight gets
    L_straight / 2 of runoff. The profile dips toward zero at the midpoint
    but doesn't flatten there."""
    arcs = [
        {"s_a": 300.0, "s_b": 400.0, "target_bank_deg": 30.0, "runoff_length": 300.0},
        {"s_a": 600.0, "s_b": 700.0, "target_bank_deg": 30.0, "runoff_length": 300.0},
    ]
    total = 1000.0
    profile = compute_banking_profile(arcs, total, table_spacing=1.0)
    # Gap = 200 mm < 2 × 300 = 600 → clipped. Mid at s=500, bank should be 0.
    assert _lookup(profile, 500.0) == pytest.approx(0.0, abs=0.5)
    # Midpoints of arcs still hit target.
    assert _lookup(profile, 350.0) == pytest.approx(30.0, abs=0.1)
    assert _lookup(profile, 650.0) == pytest.approx(30.0, abs=0.1)
    # No flat-zero region — 50 mm either side of the midpoint, bank is still
    # well above zero (smootherstep over 100 mm of half-runoff).
    assert _lookup(profile, 450.0) > 10.0
    assert _lookup(profile, 550.0) > 10.0


def test_profile_smootherstep_shape_on_full_runoff():
    """With plenty of room, the runoff is exactly L_runoff on each side and
    the profile reaches zero between them (flat interior)."""
    arcs = [
        {"s_a": 500.0, "s_b": 600.0, "target_bank_deg": 20.0, "runoff_length": 150.0},
        {"s_a": 1500.0, "s_b": 1600.0, "target_bank_deg": 20.0, "runoff_length": 150.0},
    ]
    total = 2100.0
    profile = compute_banking_profile(arcs, total, table_spacing=1.0)
    # Between arcs, from s=750 (= 600 + 150) to s=1350 (= 1500 - 150), the
    # profile is flat zero.
    for s in (800.0, 1000.0, 1200.0, 1300.0):
        assert _lookup(profile, s) == pytest.approx(0.0, abs=1e-6), (
            f"bank at s={s} should be flat zero but got {_lookup(profile, s)}"
        )

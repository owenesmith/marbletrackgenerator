import math

import numpy as np
import pytest

from marble_track.errors import PathGenerationError
from marble_track.paths.base import Path3D


def _straight_line(length: float = 1000.0, n: int = 5, z: float = 0.0) -> Path3D:
    """Truly flat line along +X so arc length == x-length."""
    pts = [(float(x), 0.0, z) for x in np.linspace(0, length, n)]
    return Path3D([tuple(p) for p in pts])


def _descending_line(length: float = 1000.0, drop: float = 100.0, n: int = 5) -> Path3D:
    pts = [
        (float(x), 0.0, drop * (1.0 - x / length))
        for x in np.linspace(0, length, n)
    ]
    return Path3D([tuple(p) for p in pts])


def _circle_arc(radius: float = 100.0, turns: float = 1.0, n: int = 200) -> Path3D:
    thetas = np.linspace(0.0, 2 * math.pi * turns, n)
    pts = [(radius * math.cos(t), radius * math.sin(t), 100.0 - 20.0 * (t / (2 * math.pi * turns))) for t in thetas]
    return Path3D([tuple(p) for p in pts])


def test_rejects_too_few_points():
    with pytest.raises(PathGenerationError):
        Path3D([(0, 0, 0)])


def test_rejects_zero_length_path():
    with pytest.raises(PathGenerationError):
        Path3D([(0, 0, 0), (0, 0, 0)])


def test_length_straight_line():
    p = _straight_line(length=500.0, n=11)
    assert p.length() == pytest.approx(500.0, rel=1e-6)


def test_length_accounts_for_z():
    p = _descending_line(length=500.0, drop=100.0, n=11)
    assert p.length() == pytest.approx(math.hypot(500, 100), rel=1e-6)


def test_point_at_endpoints_and_midpoint():
    p = _descending_line(length=500.0, drop=100.0, n=11)
    total = p.length()
    assert p.point_at(0.0) == pytest.approx((0, 0, 100), abs=1e-6)
    assert p.point_at(total) == pytest.approx((500, 0, 0), abs=1e-6)
    # z varies linearly with arc length; halfway should be z=50.
    mid = p.point_at(total / 2)
    assert mid[2] == pytest.approx(50.0, abs=1e-6)


def test_tangent_on_straight_line_is_along_x():
    p = _straight_line(length=500.0, n=11)
    tx, ty, tz = p.tangent_at(100.0)
    assert tx == pytest.approx(1.0, abs=1e-3)
    assert abs(ty) < 1e-3


def test_curvature_on_straight_line_is_zero():
    p = _straight_line(length=500.0)
    assert p.curvature_at(250.0) == pytest.approx(0.0, abs=1e-6)


def test_curvature_on_circle_matches_1_over_radius():
    r = 120.0
    p = _circle_arc(radius=r, turns=1.0, n=400)
    kappa = p.curvature_at(p.length() * 0.5)
    assert kappa == pytest.approx(1.0 / r, rel=0.1)


def test_resample_produces_uniform_spacing():
    p = _straight_line(length=500.0, n=11)
    rs = p.resample(50.0)
    # After resampling, consecutive spacing should be ~50mm.
    diffs = np.diff(rs.arc_lengths)
    assert diffs.min() == pytest.approx(50.0, rel=0.05)
    assert diffs.max() == pytest.approx(50.0, rel=0.05)


def test_resample_preserves_length_approximately():
    p = _circle_arc(radius=100.0, turns=1.0, n=400)
    rs = p.resample(10.0)
    assert rs.length() == pytest.approx(p.length(), rel=0.01)


def test_banking_zero_without_profile():
    """A raw Path3D (no banking profile attached) is unbanked — banking_at
    returns 0 at every query. The old curvature-driven banking has been
    replaced by an explicit lookup table built by the path generator."""
    p = _circle_arc(radius=50.0, turns=0.5, n=200)
    assert p.banking_profile is None
    for frac in (0.0, 0.2, 0.5, 0.8, 1.0):
        assert p.banking_at(p.length() * frac) == 0.0


def test_banking_profile_lookup_returns_table_values():
    """When a profile is attached, banking_at interpolates the table linearly."""
    p = _straight_line(length=500.0, n=50)
    profile = np.array([
        [0.0, 0.0],
        [100.0, 10.0],
        [300.0, 20.0],
        [500.0, 0.0],
    ])
    p.set_banking_profile(profile)
    assert p.banking_at(0.0) == pytest.approx(0.0)
    assert p.banking_at(100.0) == pytest.approx(10.0)
    assert p.banking_at(200.0) == pytest.approx(15.0)  # linear interp 10→20
    assert p.banking_at(500.0) == pytest.approx(0.0)


def test_banking_zero_on_straight_line():
    # No profile attached → banking stays zero.
    p = _straight_line(length=500.0, n=50)
    for s in (50.0, 150.0, 300.0, 450.0):
        assert p.banking_at(s) == pytest.approx(0.0, abs=1e-6)


def test_banking_smoothly_blended_across_transition():
    """With an explicit profile, consecutive queries differ by at most a
    bounded amount (no curvature-spike artifacts)."""
    straight_pts = [(x, 0.0, 300.0 - x * 0.2) for x in np.linspace(0, 500, 50)]
    thetas = np.linspace(0, math.pi / 2, 100)
    arc_pts = [(500 + 100 * math.sin(t), 100 - 100 * math.cos(t),
                200 - 50 * (t / (math.pi / 2))) for t in thetas]
    p = Path3D(straight_pts + arc_pts[1:])
    # Attach a simple ramped profile over the path length.
    total = p.length()
    profile = np.array([[s, 0.0] for s in np.linspace(0, total, 100)])
    mid_idx = 50
    profile[mid_idx, 1] = 30.0  # synthetic spike
    p.set_banking_profile(profile)
    s_join = 500.0
    samples = np.linspace(s_join - 60, s_join + 60, 25)
    banks = np.array([p.banking_at(float(s)) for s in samples])
    max_jump = np.max(np.abs(np.diff(banks)))
    # With 30 mm window on a hand-crafted path with a tangent discontinuity
    # at the join, the ramp is gentle but not super-smooth. Real paths built
    # via Chaikin are C¹ so this edge case only shows up synthetically.
    assert max_jump < 10.0


def test_point_at_clamps_out_of_range():
    p = _straight_line(length=500.0, n=5)
    # Negative s clamps to start; beyond length clamps to end.
    assert p.point_at(-10.0) == pytest.approx(p.point_at(0.0))
    assert p.point_at(p.length() + 50) == pytest.approx(p.point_at(p.length()))

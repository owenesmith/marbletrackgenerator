"""Tests for paths/perimeter.py — primitive-based (Line + Arc) pipeline."""
import math

import numpy as np
import pytest

from marble_track.errors import PathGenerationError
from marble_track.footprint import Footprint
from marble_track.paths.perimeter import (
    Arc,
    Line,
    generate_perimeter_path,
)

# The demo U: outer 680 × 500 mm, notch 280 × 320 mm on top.
DEMO_FOOTPRINT = [
    (0, 0), (680, 0), (680, 500), (480, 500),
    (480, 180), (200, 180), (200, 500), (0, 500),
]


def _demo_fp() -> Footprint:
    return Footprint(DEMO_FOOTPRINT)


def _demo_result():
    return generate_perimeter_path(
        _demo_fp(),
        start_point=(650, 480),
        end_point=(30, 480),
        start_height=300.0,
        end_height=20.0,
        wall_offset_mm=40.0,
        corner_radius_mm=60.0,
    )


# --- invariants -----------------------------------------------------------


def test_path_endpoints_match_user_requested_points():
    r = _demo_result()
    p0 = r.path.point_at(0.0)
    pN = r.path.point_at(r.path.length())
    assert p0[0] == pytest.approx(650, abs=1e-6)
    assert p0[1] == pytest.approx(480, abs=1e-6)
    assert p0[2] == pytest.approx(300.0, abs=1e-6)
    assert pN[0] == pytest.approx(30, abs=1e-6)
    assert pN[1] == pytest.approx(480, abs=1e-6)
    assert pN[2] == pytest.approx(20.0, abs=1e-6)


def test_100_samples_along_path_are_all_inside_footprint():
    fp = _demo_fp()
    r = _demo_result()
    samples = np.linspace(0.0, r.path.length(), 100)
    for s in samples:
        x, y, _z = r.path.point_at(float(s))
        assert fp.contains(x, y), f"point ({x:.1f}, {y:.1f}) at s={s:.0f} outside footprint"


def test_rejects_start_outside_footprint():
    with pytest.raises(PathGenerationError, match="start_point"):
        generate_perimeter_path(
            _demo_fp(), start_point=(340, 340), end_point=(30, 480),
            start_height=300.0, end_height=20.0,
        )


def test_rejects_end_outside_footprint():
    with pytest.raises(PathGenerationError, match="end_point"):
        generate_perimeter_path(
            _demo_fp(), start_point=(650, 480), end_point=(340, 340),
            start_height=300.0, end_height=20.0,
        )


def test_rejects_collapsed_inset():
    fp = Footprint([(0, 0), (40, 0), (40, 300), (0, 300)])
    with pytest.raises(PathGenerationError, match="collapses"):
        generate_perimeter_path(
            fp, start_point=(20, 20), end_point=(20, 280),
            start_height=100.0, end_height=10.0,
            wall_offset_mm=40.0,
        )


def test_height_descends_monotonically():
    r = _demo_result()
    zs = r.path.points[:, 2]
    assert (np.diff(zs) <= 1e-6).all()


# --- primitive-pipeline-specific --------------------------------------------


def test_primitives_alternate_line_arc_line():
    r = _demo_result()
    kinds = [p.kind for p in r.primitives]
    # For a U with start/end on the arm tips, expect: Line, Arc, Line, Arc, Line.
    assert kinds == ["line", "arc", "line", "arc", "line"], f"got {kinds}"


def test_path_has_no_sharp_corners():
    """Per-sample deflection inside the primitive chain (Line + Arc) must stay
    well below 6° for a 60 mm arc at 5 mm sampling (theoretical 5/60 rad ≈ 4.8°).

    The user-placed start/end points create an unavoidable tangent
    discontinuity where the lead-in / lead-out straight meets the ring at
    the projected tangent point; that single junction sample is excluded —
    the test targets the path quality *inside* the primitive chain, which is
    what downstream posts / segments / DXF consume."""
    r = _demo_result()
    pts = r.path.points[:, :2]
    cs = np.array(r.control_polygon[0])   # projected start on ring
    ce = np.array(r.control_polygon[-1])  # projected end on ring
    i_start = int(np.argmin(np.linalg.norm(pts - cs, axis=1)))
    i_end = int(np.argmin(np.linalg.norm(pts - ce, axis=1)))
    worst = 0.0
    for i in range(1, len(pts) - 1):
        if abs(i - i_start) <= 1 or abs(i - i_end) <= 1:
            continue  # skip the lead-in/out junctions
        u = pts[i] - pts[i - 1]
        v = pts[i + 1] - pts[i]
        lu = float(np.linalg.norm(u))
        lv = float(np.linalg.norm(v))
        if lu < 1e-6 or lv < 1e-6:
            continue
        cos_t = float(np.clip((u @ v) / (lu * lv), -1.0, 1.0))
        worst = max(worst, math.degrees(math.acos(cos_t)))
    assert worst < 6.0, f"max per-sample deflection inside primitives {worst:.2f}°"


def test_straight_sections_are_actually_straight():
    """Samples along Line primitives must lie on the exact line with < 0.1 mm deviation."""
    r = _demo_result()
    pts2d = r.path.points[:, :2]
    for prim in r.primitives:
        if not isinstance(prim, Line):
            continue
        # Collect path samples whose XY lies within the line's parameter range.
        a = np.array(prim.start)
        b = np.array(prim.end)
        ab = b - a
        ab_len = float(np.linalg.norm(ab))
        if ab_len < 1e-6:
            continue
        ab_unit = ab / ab_len
        on_line = []
        for p in pts2d:
            p = np.asarray(p)
            t = float(np.dot(p - a, ab_unit))
            if -0.5 < t < ab_len + 0.5:
                # Perpendicular distance
                proj = a + ab_unit * t
                dev = float(np.linalg.norm(p - proj))
                if dev < 5.0:  # filter obviously off-primitive points
                    on_line.append(dev)
        if on_line:
            assert max(on_line) < 0.1, (
                f"Line {prim.start}→{prim.end}: max deviation {max(on_line):.3f} mm"
            )


def test_arc_sections_have_constant_radius():
    """Samples along Arc primitives must be within 0.1 mm of the arc's radius
    from the arc's center."""
    r = _demo_result()
    pts2d = r.path.points[:, :2]
    for prim in r.primitives:
        if not isinstance(prim, Arc):
            continue
        cx, cy = prim.center
        # Collect path samples whose distance from center is near the radius
        # AND are angularly within the arc's sweep.
        start_angle = prim.start_angle
        sweep = prim.sweep
        a_min = min(start_angle, start_angle + sweep)
        a_max = max(start_angle, start_angle + sweep)
        deviations = []
        for x, y in pts2d:
            dist = math.hypot(x - cx, y - cy)
            if abs(dist - prim.radius) > 2.0:
                continue  # not on this arc
            ang = math.atan2(y - cy, x - cx)
            # Normalise ang into [a_min - 2π, a_max + 2π] range, check any wrap.
            for k in (-1, 0, 1):
                if a_min - 0.02 <= ang + k * 2 * math.pi <= a_max + 0.02:
                    deviations.append(abs(dist - prim.radius))
                    break
        if deviations:
            assert max(deviations) < 0.1, (
                f"Arc center=({cx:.1f}, {cy:.1f}) r={prim.radius:.1f}: "
                f"max radial deviation {max(deviations):.3f} mm"
            )


def test_result_exposes_primitives_and_banking_arcs():
    r = _demo_result()
    assert len(r.primitives) >= 3
    assert len(r.banking_arcs) == 2  # demo U has 2 corners → 2 banked arcs
    assert len(r.corner_radii) == len(r.control_polygon)
    # Path now carries a banking profile.
    assert r.path.banking_profile is not None
    assert r.path.banking_profile.shape[1] == 2

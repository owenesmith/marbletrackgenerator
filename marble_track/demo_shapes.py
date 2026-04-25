"""Demo footprint builders.

The half-octagon U is constructed programmatically from six equal-width
planks (two vertical arms, two 45° diagonal panels, two horizontal bottom
halves) joined with 22.5° miters — i.e. the interior angle at every joint
is 135° (a regular half-octagon). The outer-miter vertex for each joint is
the intersection of the two ``plank_width``-offset inner edges; we compute
this analytically rather than eyeballing it, so the plank widths are
exactly equal by construction.
"""
from __future__ import annotations

import math


def build_octagonal_u_footprint(
    plank_width: float = 100.0,
    bottom_half_width: float = 100.0,
    arm_height: float = 300.0,
) -> tuple[list[tuple[float, float]], list[float]]:
    """Return ``(vertices, plank_widths)`` for the half-octagon U.

    ``vertices`` is a 12-point list (CCW, with interior on the left); the
    polygon's bounding-box lower-left is shifted to ``(0, 0)`` for display.
    ``plank_widths`` is the measured perpendicular distance between inner
    and outer edges for each of the six planks: all should equal
    ``plank_width`` to within ~1 e-6 mm.
    """
    w = float(plank_width)
    b = float(bottom_half_width)
    h = float(arm_height)

    # Miter inset: for two ``w``-wide planks meeting at a 135° interior
    # angle, the outer-corner vertex sits ``w · tan(22.5°)`` further along
    # each adjoining plank than the inner corner does.
    miter_inset = w * math.tan(math.radians(22.5))

    # Build vertices with origin at the inner-center of the bottom plank.
    # Walking CCW around the whole polygon (outer first, then up through the
    # notch on the return leg).
    outer_corners: list[tuple[float, float]] = [
        (-(b + 2 * w), w + h),                    # 0  top-left outer corner of left arm
        (-(b + 2 * w), w - miter_inset),          # 1  left-arm ↔ left-diag outer miter
        (-(b + miter_inset), -w),                 # 2  left-diag ↔ bottom outer miter
        ( (b + miter_inset), -w),                 # 3  bottom ↔ right-diag outer miter
        ( (b + 2 * w), w - miter_inset),          # 4  right-diag ↔ right-arm outer miter
        ( (b + 2 * w), w + h),                    # 5  top-right outer corner of right arm
    ]
    inner_corners: list[tuple[float, float]] = [
        ( (b + w), w + h),                        # 6  top of right inner wall
        ( (b + w), w),                            # 7  bottom of right inner wall (start of notch floor)
        (  b,       0),                           # 8  inner bottom-right (start of right 45° inside)
        ( -b,       0),                           # 9  inner bottom-left  (end of left 45° inside)
        (-(b + w), w),                            # 10 bottom of left inner wall
        (-(b + w), w + h),                        # 11 top of left inner wall
    ]
    vertices = outer_corners + inner_corners

    # Shift so bbox bottom-left is at the origin; the U's axis of vertical
    # symmetry is at x = bbox_width / 2 = b + 2w.
    min_x = min(v[0] for v in vertices)
    min_y = min(v[1] for v in vertices)
    vertices = [(v[0] - min_x, v[1] - min_y) for v in vertices]

    plank_widths = _measure_plank_widths(vertices)
    return vertices, plank_widths


# --- internals ------------------------------------------------------------


def _perp_distance(inner_a, inner_b, outer_p) -> float:
    """Perpendicular distance from ``outer_p`` to the line through
    ``inner_a`` and ``inner_b``. Always positive."""
    dx = inner_b[0] - inner_a[0]
    dy = inner_b[1] - inner_a[1]
    L = math.hypot(dx, dy)
    if L < 1e-9:
        return 0.0
    return abs((outer_p[0] - inner_a[0]) * dy - (outer_p[1] - inner_a[1]) * dx) / L


def _measure_plank_widths(vertices: list[tuple[float, float]]) -> list[float]:
    """Measure the six plank widths of the octagonal U vertex list.

    Relies on the vertex layout produced by :func:`build_octagonal_u_footprint`:
    indices 0–5 = outer corners, 6–11 = inner corners (walking CCW)."""
    v = vertices
    return [
        _perp_distance(v[11], v[10], v[0]),   # left vertical arm
        _perp_distance(v[10], v[9],  v[1]),   # left 45° diagonal
        _perp_distance(v[9],  v[8],  v[2]),   # left bottom half
        _perp_distance(v[8],  v[9],  v[3]),   # right bottom half (same line, other outer)
        _perp_distance(v[8],  v[7],  v[3]),   # right 45° diagonal
        _perp_distance(v[7],  v[6],  v[4]),   # right vertical arm
    ]

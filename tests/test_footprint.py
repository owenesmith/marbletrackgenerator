import pytest

from marble_track.errors import FootprintTooLargeError
from marble_track.footprint import MAX_DIMENSION_MM, Footprint, from_inches


def _square(size: float, offset: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    ox, oy = offset
    return [(ox, oy), (ox + size, oy), (ox + size, oy + size), (ox, oy + size)]


def test_square_footprint_bounds_and_area():
    fp = Footprint(_square(500))
    b = fp.bounds()
    assert b.width == pytest.approx(500)
    assert b.height == pytest.approx(500)
    assert fp.area() == pytest.approx(500 * 500)


def test_contains_point_inside_and_outside():
    fp = Footprint(_square(400))
    assert fp.contains(200, 200) is True
    assert fp.contains(-10, 200) is False
    assert fp.contains(500, 500) is False


def test_contains_includes_boundary():
    fp = Footprint(_square(400))
    # On the exterior: still considered inside (covers boundary).
    assert fp.contains(0, 200) is True
    assert fp.contains(400, 200) is True


def test_inset_shrinks_footprint():
    fp = Footprint(_square(400))
    shrunk = fp.inset(20)
    from shapely.geometry import Point
    assert not shrunk.contains(Point(0.0, 200.0))
    assert shrunk.contains(Point(100, 200))


def test_oversize_footprint_rejected():
    big = MAX_DIMENSION_MM + 5
    with pytest.raises(FootprintTooLargeError):
        Footprint(_square(big))


def test_exactly_28_inches_ok():
    fp = Footprint(_square(MAX_DIMENSION_MM))
    assert fp.bounds().width == pytest.approx(MAX_DIMENSION_MM)


def test_from_inches_conversion():
    mm = from_inches([(0, 0), (1, 0), (1, 1), (0, 1)])
    assert mm[1][0] == pytest.approx(25.4)
    assert mm[2][1] == pytest.approx(25.4)


def test_centroid_of_u_shape_is_inside_the_polygon():
    # Thin U opening upward: the geometric centroid falls in the notch, so
    # centroid() must fall back to a representative interior point.
    outer = [(0, 0), (600, 0), (600, 500), (400, 500), (400, 200), (200, 200), (200, 500), (0, 500)]
    fp = Footprint(outer)
    cx, cy = fp.centroid()
    assert fp.contains(cx, cy)


def test_centroid_of_convex_shape_matches_geometric_centroid():
    fp = Footprint(_square(400))
    cx, cy = fp.centroid()
    assert cx == pytest.approx(200)
    assert cy == pytest.approx(200)


def test_minimum_vertices_enforced():
    with pytest.raises(ValueError):
        Footprint([(0, 0), (10, 0)])

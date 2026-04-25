import math

import numpy as np
import pytest

from marble_track.errors import SegmentTooLargeError
from marble_track.paths.base import Path3D
from marble_track.posts import (
    A1_MINI_LIMIT_MM,
    BASE_Z_MM,
    DOWEL_SOCKET_DEPTH_MM,
    MAX_SEGMENT_LENGTH_MM,
    compute_segments,
    place_posts,
)


def _flat_line(length: float = 500.0, z: float = 100.0, n: int = 11) -> Path3D:
    return Path3D([(float(x), 0.0, z) for x in np.linspace(0, length, n)])


def _descending_line(length: float = 500.0, start_z: float = 300.0, end_z: float = 20.0, n: int = 51) -> Path3D:
    return Path3D(
        [
            (float(x), 0.0, start_z + (end_z - start_z) * (x / length))
            for x in np.linspace(0, length, n)
        ]
    )


def test_posts_are_numbered_sequentially_from_one():
    path = _flat_line(length=400.0)
    posts = place_posts(path, segment_length_mm=50.0)
    ids = [p.post_id for p in posts]
    assert ids == list(range(1, len(posts) + 1))


def test_post_count_matches_ceil_of_length_over_spacing():
    path = _flat_line(length=400.0)
    posts = place_posts(path, segment_length_mm=50.0)
    assert len(posts) == 9  # 8 intervals of 50mm + 1 closing post
    assert posts[0].path_s == pytest.approx(0.0)
    assert posts[-1].path_s == pytest.approx(path.length())


def test_posts_span_full_length_even_when_not_divisible():
    path = _flat_line(length=473.0)
    posts = place_posts(path, segment_length_mm=50.0)
    # ceil(473 / 50) = 10 intervals, 11 posts. Spacing = 47.3 mm each.
    assert len(posts) == 11
    assert posts[-1].path_s == pytest.approx(473.0)
    spacings = np.diff([p.path_s for p in posts])
    assert spacings.max() < 50.0
    assert spacings.min() > 0


def test_dowel_length_formula():
    path = _flat_line(length=500.0, z=120.0)
    posts = place_posts(path, segment_length_mm=50.0)
    for p in posts:
        assert p.dowel_length == pytest.approx(120.0 - BASE_Z_MM + DOWEL_SOCKET_DEPTH_MM)
        assert p.dowel_length == pytest.approx(128.0)


def test_dowel_length_varies_with_centerline_z():
    path = _descending_line(length=1000.0, start_z=300.0, end_z=20.0)
    posts = place_posts(path, segment_length_mm=100.0)
    # First post at the top has the longest dowel, last has the shortest.
    assert posts[0].dowel_length > posts[-1].dowel_length
    assert posts[0].dowel_length == pytest.approx(300.0 + DOWEL_SOCKET_DEPTH_MM)
    assert posts[-1].dowel_length == pytest.approx(20.0 + DOWEL_SOCKET_DEPTH_MM)


def test_segments_between_default_spaced_posts_are_small():
    path = _flat_line(length=500.0)
    posts = place_posts(path, segment_length_mm=50.0)
    segs = compute_segments(path, posts)
    assert len(segs) == len(posts) - 1
    for s in segs:
        assert s.length_mm <= MAX_SEGMENT_LENGTH_MM
        assert s.length_mm == pytest.approx(50.0)


def test_segments_are_numbered_sequentially():
    path = _flat_line(length=500.0)
    posts = place_posts(path, segment_length_mm=50.0)
    segs = compute_segments(path, posts)
    assert [s.segment_id for s in segs] == list(range(1, len(segs) + 1))


def test_segments_split_when_post_spacing_exceeds_limit():
    # Force post spacing of 400mm, which exceeds the 170mm A1 mini limit and
    # must be split internally into sub-segments with butt joints.
    path = _flat_line(length=800.0)
    posts = place_posts(path, segment_length_mm=400.0)
    segs = compute_segments(path, posts)
    # Every segment must respect the limit.
    for s in segs:
        assert s.length_mm <= MAX_SEGMENT_LENGTH_MM + 1e-6
    # 400mm / 170mm -> 3 sub-segments per inter-post span; 2 spans -> 6 total.
    assert len(segs) == 6


def test_splits_create_butt_joints_without_extra_posts():
    path = _flat_line(length=800.0)
    posts = place_posts(path, segment_length_mm=400.0)
    segs = compute_segments(path, posts)
    # Only the first and last sub-segment in a post-to-post span have a post id;
    # the middle ones butt-join (both endpoints None).
    for seg in segs:
        pair = (seg.start_post_id, seg.end_post_id)
        # valid shapes: (post, None), (None, None), (None, post)
        assert pair != (None, None) or seg.length_mm <= MAX_SEGMENT_LENGTH_MM
    # At least one butt-jointed span on both sides must exist.
    assert any(s.start_post_id is None for s in segs)
    assert any(s.end_post_id is None for s in segs)


def test_segments_never_exceed_180_limit_for_realistic_spiral():
    # Long curvy path: segments from default 50mm spacing should all be fine.
    thetas = np.linspace(0, 6 * math.pi, 600)
    pts = [
        (float(200 * math.cos(t)), float(200 * math.sin(t)),
         float(300 - 280 * (t / (6 * math.pi))))
        for t in thetas
    ]
    path = Path3D(pts)
    posts = place_posts(path, segment_length_mm=50.0)
    segs = compute_segments(path, posts)
    for s in segs:
        assert s.length_mm < A1_MINI_LIMIT_MM


def test_compute_segments_raises_on_single_post():
    path = _flat_line(length=100.0)
    with pytest.raises(ValueError):
        compute_segments(path, [place_posts(path, 200.0)[0]])

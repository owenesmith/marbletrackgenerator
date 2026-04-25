"""Tests for the on-wood filtering behavior of place_posts."""
import math

import numpy as np
import pytest

from marble_track.errors import PathGenerationError
from marble_track.footprint import Footprint
from marble_track.paths.base import Path3D
from marble_track.posts import MAX_SEGMENT_LENGTH_MM, compute_segments, place_posts


# 3-board U footprint (same as u_route tests)
U_FOOTPRINT = [
    (0.0, 0.0), (457.0, 0.0),
    (457.0, 584.0), (330.0, 584.0),
    (330.0, 127.0), (127.0, 127.0),
    (127.0, 584.0), (0.0, 584.0),
]


def test_filter_drops_off_wood_candidates():
    """Path that zig-zags in and out of the footprint — off-wood candidates
    must be dropped."""
    fp = Footprint(U_FOOTPRINT)
    # Path zig-zagging across x=227 (middle of the U's hole): every other point
    # is in the hole (off-wood).
    pts = []
    for i in range(11):
        t = i / 10.0
        x = 63.0 if i % 2 == 0 else 228.0  # alternating on-arm / in-hole
        y = 200.0 + t * 300.0
        z = 300.0 - t * 280.0
        pts.append((x, y, z))
    path = Path3D(pts)
    posts_no_filter = place_posts(path, segment_length_mm=60.0)
    posts_filtered = place_posts(path, segment_length_mm=60.0, footprint=fp)
    # Filtered should have strictly fewer posts, and none in the hole.
    assert len(posts_filtered) < len(posts_no_filter)
    for p in posts_filtered:
        assert fp.contains(p.x, p.y), f"post {p.post_id} at ({p.x}, {p.y}) is off-wood"


def test_filter_renumbers_posts_sequentially():
    fp = Footprint(U_FOOTPRINT)
    # Simple path along the left arm: all posts on wood.
    pts = [(63.0, y, 300.0 - y * 0.3) for y in np.linspace(127.0, 580.0, 50)]
    path = Path3D(pts)
    posts = place_posts(path, segment_length_mm=50.0, footprint=fp)
    ids = [p.post_id for p in posts]
    assert ids == list(range(1, len(posts) + 1))


def test_filter_rejects_off_wood_start():
    fp = Footprint(U_FOOTPRINT)
    # Path starting in the U's hole.
    pts = [(228.0, y, 300.0 - y * 0.3) for y in np.linspace(200.0, 580.0, 30)]
    path = Path3D(pts)
    with pytest.raises(PathGenerationError, match="first post"):
        place_posts(path, segment_length_mm=50.0, footprint=fp)


def test_filter_rejects_off_wood_end():
    fp = Footprint(U_FOOTPRINT)
    pts = [(63.0, 127.0, 300.0 + i) for i in range(-5, 5)]  # dummy z
    pts = [(x, y, z) for (x, y, z) in pts]
    # Add a final point off-wood in the hole
    pts.append((228.0, 300.0, 10.0))
    path = Path3D(pts)
    with pytest.raises(PathGenerationError, match="last post"):
        place_posts(path, segment_length_mm=80.0, footprint=fp)


def test_compute_segments_splits_large_gaps_from_filtered_posts():
    """When posts are filtered, consecutive remaining posts can be much
    further apart than the original spacing. compute_segments must still
    produce sub-segments ≤ MAX_SEGMENT_LENGTH_MM by inserting butt joints."""
    fp = Footprint(U_FOOTPRINT)
    # Path: along the back board (on-wood), arcs into the hole (off-wood),
    # then along to the right arm (on-wood). We fake this with a simple
    # 3-part polyline.
    pts = (
        [(63.0, y, 300.0) for y in np.linspace(127.0, 580.0, 15)]            # left arm
        + [(x, 580.0, 300.0) for x in np.linspace(63.0, 394.0, 15)[1:]]      # over the hole
        + [(394.0, y, 300.0 - (580.0 - y) * 0.3) for y in np.linspace(580.0, 127.0, 15)[1:]]  # right arm
    )
    path = Path3D(pts)
    posts = place_posts(path, segment_length_mm=50.0, footprint=fp)
    segs = compute_segments(path, posts)
    # Every segment must respect the A1 mini length cap.
    for s in segs:
        assert s.length_mm <= MAX_SEGMENT_LENGTH_MM + 1e-6, (
            f"segment {s.segment_id} length {s.length_mm:.1f} exceeds cap"
        )
    # There must be at least one butt-jointed pair (mid-gap sub-segment
    # with None on at least one end).
    assert any(s.start_post_id is None or s.end_post_id is None for s in segs)


def test_no_filter_defaults_to_all_posts_on_wood():
    """Without footprint arg, place_posts doesn't filter — matches old behavior."""
    pts = [(228.0, y, 300.0 - y * 0.3) for y in np.linspace(200.0, 580.0, 20)]
    path = Path3D(pts)
    posts = place_posts(path, segment_length_mm=60.0)
    # All candidates kept.
    assert len(posts) == math.ceil(path.length() / 60.0) + 1

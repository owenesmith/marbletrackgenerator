from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .errors import PathGenerationError, SegmentTooLargeError
from .footprint import Footprint
from .paths.base import Path3D

# The Bambu A1 mini build volume is 180×180×180mm. We leave a 10mm margin so
# the segment is well within the envelope.
A1_MINI_LIMIT_MM = 180.0
SEGMENT_MARGIN_MM = 10.0
MAX_SEGMENT_LENGTH_MM = A1_MINI_LIMIT_MM - SEGMENT_MARGIN_MM  # 170 mm

DOWEL_SOCKET_DEPTH_MM = 8.0
DOWEL_DIAMETER_MM = 6.35  # 1/4" hardwood dowel
BASE_Z_MM = 0.0


@dataclass(frozen=True)
class Post:
    post_id: int  # 1-indexed, start → end
    x: float
    y: float
    path_s: float      # arc length from path start
    centerline_z: float  # z of the track centerline above this post
    dowel_length: float  # cut length for the dowel


@dataclass(frozen=True)
class SegmentSpec:
    segment_id: int  # 1-indexed, start → end
    s_start: float
    s_end: float
    start_post_id: int | None  # None if this end butts to another segment
    end_post_id: int | None

    @property
    def length_mm(self) -> float:
        return self.s_end - self.s_start


def place_posts(
    path: Path3D,
    segment_length_mm: float = 50.0,
    footprint: Footprint | None = None,
) -> list[Post]:
    """Place posts along the path with uniform arc-length spacing.

    Posts are numbered 1..N from the start of the path to the end. Spacing is
    the total path length divided evenly so the first post sits at s=0 and the
    last sits at s=length (no dangling stub segment at the end).

    If ``footprint`` is provided, posts whose (x, y) falls off the wood are
    **skipped** (the track continues over them as butt-jointed sub-segments).
    The very first and last candidates must lie on the wood — they always
    become posts #1 and #N; if either lands off the wood we raise, because
    the end anchors have nothing to mount to.

    dowel_length = centerline_z − BASE_Z_MM + DOWEL_SOCKET_DEPTH_MM
    """
    if segment_length_mm <= 0:
        raise ValueError("segment_length_mm must be > 0")

    total = path.length()
    if total <= 0:
        raise ValueError("path must have positive length")

    n_intervals = max(1, int(math.ceil(total / segment_length_mm)))
    n_candidates = n_intervals + 1

    kept: list[Post] = []
    for i in range(n_candidates):
        s = total * i / n_intervals
        x, y, z = path.point_at(s)
        if footprint is not None and not footprint.contains(x, y):
            is_terminal = (i == 0 or i == n_candidates - 1)
            if is_terminal:
                which = "first" if i == 0 else "last"
                raise PathGenerationError(
                    f"{which} post ({x:.1f}, {y:.1f}) is off the wood — "
                    f"move the start/end inside the footprint."
                )
            continue
        kept.append(
            Post(
                post_id=len(kept) + 1,  # renumber after filtering
                x=x,
                y=y,
                path_s=s,
                centerline_z=z,
                dowel_length=z - BASE_Z_MM + DOWEL_SOCKET_DEPTH_MM,
            )
        )
    return kept


def compute_segments(
    path: Path3D,
    posts: Sequence[Post],
    max_length_mm: float = MAX_SEGMENT_LENGTH_MM,
) -> list[SegmentSpec]:
    """Build segment specs between adjacent posts.

    If arc length between two adjacent posts exceeds ``max_length_mm``, the
    interval is split into equal sub-segments joined by butt joints (no extra
    dowel at the split). Every resulting SegmentSpec satisfies length ≤ max.
    """
    _ = path  # path passed for parity/typing; lengths come from post.path_s
    if max_length_mm <= 0:
        raise ValueError("max_length_mm must be > 0")
    if len(posts) < 2:
        raise ValueError("need at least 2 posts to form segments")

    segments: list[SegmentSpec] = []
    seg_id = 1
    for i in range(len(posts) - 1):
        s_a = posts[i].path_s
        s_b = posts[i + 1].path_s
        span = s_b - s_a
        if span <= 0:
            continue
        n = max(1, int(math.ceil(span / max_length_mm)))
        for j in range(n):
            s_start = s_a + span * j / n
            s_end = s_a + span * (j + 1) / n
            start_post = posts[i].post_id if j == 0 else None
            end_post = posts[i + 1].post_id if j == n - 1 else None
            segments.append(
                SegmentSpec(
                    segment_id=seg_id,
                    s_start=s_start,
                    s_end=s_end,
                    start_post_id=start_post,
                    end_post_id=end_post,
                )
            )
            seg_id += 1

    for seg in segments:
        if seg.length_mm > max_length_mm + 1e-6:
            raise SegmentTooLargeError(
                f"Segment {seg.segment_id} is {seg.length_mm:.1f}mm, exceeds {max_length_mm}mm"
            )
    return segments

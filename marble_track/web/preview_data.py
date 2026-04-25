"""Serialize pipeline results into a JSON payload for the Three.js viewer —
polylines for the rails, post positions, footprint outline, optional inset
ring / start / end markers, and summary stats.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..footprint import Footprint
from ..paths.base import Path3D
from ..posts import Post, SegmentSpec


def build_preview_data(
    *,
    footprint: Footprint,
    centerline: Path3D,
    posts: list[Post],
    specs: list[SegmentSpec],
    ball_diameter: float,
    max_bank_deg: float = 30.0,
    base_thickness_mm: float = 18.0,
    rail_samples: int = 900,
    inset_ring=None,
    start_point: tuple[float, float] | None = None,
    end_point: tuple[float, float] | None = None,
) -> dict[str, Any]:
    gap = ball_diameter - 14.0
    half_gap = gap * 0.5

    total = centerline.length()
    s_values = np.linspace(0.0, total, rail_samples)

    centerline_pts: list[list[float]] = []
    left_pts: list[list[float]] = []
    right_pts: list[list[float]] = []

    for s in s_values:
        origin = np.array(centerline.point_at(float(s)))
        t = np.array(centerline.tangent_at(float(s)))
        t_xy = t.copy()
        t_xy[2] = 0.0
        n = np.linalg.norm(t_xy)
        if n < 1e-6:
            normal = np.array([1.0, 0.0, 0.0])
        else:
            t_xy /= n
            normal = np.array([t_xy[1], -t_xy[0], 0.0])
        bank_rad = math.radians(centerline.banking_at(float(s), max_bank_deg=max_bank_deg))
        banked_normal = _rotate(normal, t, bank_rad)

        centerline_pts.append([float(v) for v in origin])
        left_pts.append([float(v) for v in (origin + half_gap * banked_normal)])
        right_pts.append([float(v) for v in (origin - half_gap * banked_normal)])

    fp_verts = [[float(x), float(y)]
                for (x, y) in list(footprint.polygon.exterior.coords)[:-1]]

    ring_verts = None
    if inset_ring is not None and not inset_ring.is_empty:
        ring_verts = [[float(x), float(y)] for (x, y) in list(inset_ring.coords)]

    max_seg = max((s.length_mm for s in specs), default=0.0)

    return {
        "footprint": fp_verts,
        "inset_ring": ring_verts,
        "base_thickness_mm": base_thickness_mm,
        "ball_diameter_mm": ball_diameter,
        "start_point": [float(start_point[0]), float(start_point[1])] if start_point else None,
        "end_point":   [float(end_point[0]),   float(end_point[1])]   if end_point   else None,
        "posts": [
            {
                "id": p.post_id,
                "x": p.x,
                "y": p.y,
                "centerline_z": p.centerline_z,
                "dowel_length": p.dowel_length,
            }
            for p in posts
        ],
        "centerline": centerline_pts,
        "rails": {"left": left_pts, "right": right_pts},
        "stats": {
            "length_mm": float(total),
            "n_posts": len(posts),
            "n_segments": len(specs),
            "max_segment_mm": float(max_seg),
            "footprint_width_mm": float(footprint.bounds().width),
            "footprint_height_mm": float(footprint.bounds().height),
            "start_z": float(centerline.point_at(0.0)[2]),
            "end_z": float(centerline.point_at(total)[2]),
        },
    }


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / max(np.linalg.norm(axis), 1e-12)
    c = math.cos(angle)
    s = math.sin(angle)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)

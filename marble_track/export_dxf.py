"""Write the CNC base DXF with layered geometry.

Layers:
  FOOTPRINT  (continuous) — outer cut outline
  DRILL      (continuous) — CIRCLE per post at the dowel radius, POINT at center
  PATH_REF   (dashed)     — centerline projected to z=0, reference only
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path as _FPath
from typing import Sequence

import ezdxf
from ezdxf.enums import TextEntityAlignment

from .footprint import Footprint
from .paths.base import Path3D
from .posts import DOWEL_DIAMETER_MM, Post

DEFAULT_DOWEL_CLEARANCE_MM = 0.05  # tighten the drill bit slightly so dowel friction-fits
LAYER_FOOTPRINT = "FOOTPRINT"
LAYER_DRILL = "DRILL"
LAYER_PATH_REF = "PATH_REF"


def write_base_dxf(
    path_file: _FPath,
    footprint: Footprint,
    posts: Sequence[Post],
    centerline: Path3D,
    dowel_diameter_mm: float = DOWEL_DIAMETER_MM,
    dowel_clearance_mm: float = DEFAULT_DOWEL_CLEARANCE_MM,
    parameters: dict | None = None,
) -> _FPath:
    """Write a DXF to ``path_file`` and return the written path."""
    doc = ezdxf.new(setup=True)
    doc.units = ezdxf.units.MM

    layers = doc.layers
    if not layers.has_entry(LAYER_FOOTPRINT):
        layers.add(LAYER_FOOTPRINT, color=5)   # blue
    if not layers.has_entry(LAYER_DRILL):
        layers.add(LAYER_DRILL, color=2)       # yellow
    if not layers.has_entry(LAYER_PATH_REF):
        layers.add(LAYER_PATH_REF, color=3, linetype="DASHED")  # green

    msp = doc.modelspace()

    # -- header block as TEXT entities at z=0, bottom-left of modelspace ---
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_lines = [
        f"marble_track base.dxf — generated {ts}",
    ]
    if parameters:
        for k, v in parameters.items():
            header_lines.append(f"  {k}: {v}")
    header_lines.append(f"  posts: {len(posts)}")
    header_lines.append(f"  centerline length: {centerline.length():.1f} mm")

    b = footprint.bounds()
    text_y = b.miny - 40
    for i, line in enumerate(header_lines):
        msp.add_text(
            line,
            dxfattribs={"layer": "0", "height": 5.0},
        ).set_placement((b.minx, text_y - i * 7.0), align=TextEntityAlignment.LEFT)

    # -- FOOTPRINT layer ----------------------------------------------------
    fp_coords = list(footprint.polygon.exterior.coords)
    msp.add_lwpolyline(fp_coords, dxfattribs={"layer": LAYER_FOOTPRINT, "closed": True})

    # -- DRILL layer --------------------------------------------------------
    drill_radius = (dowel_diameter_mm - dowel_clearance_mm) / 2.0
    for post in posts:
        cx, cy = post.x, post.y
        msp.add_circle((cx, cy), drill_radius, dxfattribs={"layer": LAYER_DRILL})
        msp.add_point((cx, cy), dxfattribs={"layer": LAYER_DRILL})
        msp.add_text(
            str(post.post_id),
            dxfattribs={"layer": LAYER_DRILL, "height": 3.0},
        ).set_placement(
            (cx + 5.0, cy + 5.0),
            align=TextEntityAlignment.LEFT,
        )

    # -- PATH_REF layer (centerline projected to z=0) ----------------------
    proj = [(float(p[0]), float(p[1])) for p in centerline.points]
    if len(proj) >= 2:
        msp.add_lwpolyline(proj, dxfattribs={"layer": LAYER_PATH_REF, "linetype": "DASHED"})

    doc.saveas(path_file)
    return path_file


def write_cut_list_csv(
    path_file: _FPath,
    posts: Sequence[Post],
) -> _FPath:
    """CSV columns: post_id, x_mm, y_mm, dowel_length_mm, segment_before, segment_after.

    For post N, ``segment_before`` = N-1 (the segment ending at this post, None for first post)
    ``segment_after``  = N (the segment starting at this post, None for last post)
    """
    import csv
    rows = []
    n = len(posts)
    for i, post in enumerate(posts):
        rows.append(
            {
                "post_id": post.post_id,
                "x_mm": f"{post.x:.3f}",
                "y_mm": f"{post.y:.3f}",
                "dowel_length_mm": f"{post.dowel_length:.2f}",
                "segment_before": "" if i == 0 else str(i),
                "segment_after": "" if i == n - 1 else str(i + 1),
            }
        )
    with open(path_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "post_id",
                "x_mm",
                "y_mm",
                "dowel_length_mm",
                "segment_before",
                "segment_after",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path_file

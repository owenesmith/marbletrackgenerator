"""Command-line entry point for the marble-track pipeline."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Sequence

from .export_dxf import write_base_dxf, write_cut_list_csv
from .footprint import Footprint
from .paths.perimeter import generate_perimeter_path
from .posts import compute_segments, place_posts
from .demo_shapes import build_octagonal_u_footprint
from .preview import render_banking_profile, render_preview, render_top_view
from .segments import export_segments_stl

# --- octagonal-half demo U (default) ---
# Built from 6 equal-width planks (100 mm) mitered at 22.5°. See
# marble_track.demo_shapes.build_octagonal_u_footprint for the construction;
# plank widths are measured at build time and logged to verify geometric consistency.
_DEMO_OCT, _DEMO_OCT_PLANK_WIDTHS = build_octagonal_u_footprint(
    plank_width=100.0, bottom_half_width=100.0, arm_height=300.0,
)
# Start/end are auto-detected from the U's arm tops — no longer passed in.

# --- rectangular demo U (regression) ---
_DEMO_RECT = [
    (0, 0), (680, 0), (680, 500), (480, 500),
    (480, 180), (200, 180), (200, 500), (0, 500),
]

# Active demo (switched via --demo-shape)
_DEMO_FOOTPRINT = _DEMO_OCT


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="marble_track",
        description="Generate a CNC-drillable base + 3D-printable track segments.",
    )
    parser.add_argument("--demo", action="store_true",
                        help="Run the hardcoded U-shape demo end-to-end.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                        help="Where to write generated files (default: ./output/).")
    parser.add_argument("--ball-diameter", type=float, default=44.0)
    parser.add_argument("--start-height", type=float, default=300.0)
    parser.add_argument("--end-height", type=float, default=20.0)
    parser.add_argument("--segment-length", type=float, default=50.0,
                        help="Target post-to-post arc length (mm).")
    parser.add_argument("--wall-offset", type=float, default=6.35,
                        help="Minimum distance from any footprint wall (mm). Default 1/4″ dowel radius.")
    parser.add_argument("--corner-radius", type=float, default=60.0,
                        help="Fillet radius applied to every interior path corner (mm).")
    parser.add_argument("--lap-count", type=int, default=1,
                        help="Number of ring laps (Phase 2 will spiral inward).")
    parser.add_argument("--units", choices=("mm", "in"), default="mm")
    parser.add_argument("--no-stl", action="store_true",
                        help="Skip STL generation (faster for iterating).")
    parser.add_argument("--checkpoint-top-only", action="store_true",
                        help="Only produce preview_top.png then stop. Use this to "
                             "sanity-check the 2D path before building STL/DXF.")
    parser.add_argument("--demo-shape", choices=("oct", "rect"), default="oct",
                        help="Demo footprint: 'oct' = half-octagon U (default), "
                             "'rect' = rectangular U (regression).")

    args = parser.parse_args(argv)
    if args.units == "in":
        args.start_height *= 25.4
        args.end_height *= 25.4
        args.segment_length *= 25.4
        args.wall_offset *= 25.4

    if not args.demo:
        parser.error("Currently only --demo is wired up.")

    fp_verts = _DEMO_RECT if args.demo_shape == "rect" else _DEMO_OCT

    return _run_pipeline(
        output_dir=args.output_dir,
        ball_diameter=args.ball_diameter,
        start_height=args.start_height,
        end_height=args.end_height,
        segment_length=args.segment_length,
        wall_offset=args.wall_offset,
        corner_radius=args.corner_radius,
        lap_count=args.lap_count,
        skip_stl=args.no_stl,
        checkpoint_top_only=args.checkpoint_top_only,
        footprint_vertices=fp_verts,
    )


def _run_pipeline(
    *,
    output_dir: Path,
    ball_diameter: float,
    start_height: float,
    end_height: float,
    segment_length: float,
    wall_offset: float,
    corner_radius: float,
    lap_count: int,
    skip_stl: bool,
    checkpoint_top_only: bool,
    footprint_vertices,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("segment_*.stl"):
        stale.unlink()

    footprint = Footprint(footprint_vertices)
    print(f"[demo] Loaded octagonal U, plank widths: "
          f"{[round(w, 2) for w in _DEMO_OCT_PLANK_WIDTHS]}")
    print(f"[1/6] Demo footprint vertices: {len(footprint_vertices)}  "
          f"(first 3: {[(round(x, 1), round(y, 1)) for x, y in footprint_vertices[:3]]}...)")
    print(f"      footprint: bbox {footprint.bounds().width:.0f} × "
          f"{footprint.bounds().height:.0f} mm; area {footprint.area():.0f} mm²")

    t = time.time()
    result = generate_perimeter_path(
        footprint,
        start_height=start_height,
        end_height=end_height,
        min_wall_clearance_mm=wall_offset,
        lap_count=lap_count,
    )
    start_point = (result.projected_start.x, result.projected_start.y)
    end_point = (result.projected_end.x, result.projected_end.y)
    path = result.path
    filleted = [r for r in result.corner_radii if r > 0.1]
    print(f"[2/6] perimeter: {path.length():.0f} mm "
          f"(ring {result.inset_ring.length:.0f} mm × {lap_count} lap{'s' if lap_count != 1 else ''}, "
          f"direction {'CCW' if result.direction > 0 else 'CW'}, "
          f"{len(filleted)} corners filleted) "
          f"in {time.time()-t:.2f}s")

    # Top-down sanity-check render first (fast, under 0.5 s).
    top_png = render_top_view(
        footprint=footprint,
        centerline=path,
        png_path=output_dir / "preview_top.png",
        inset_ring=result.inset_ring,
        start_point=start_point,
        end_point=end_point,
        wall_offset_mm=wall_offset,
        control_polygon=list(getattr(result, "control_polygon", []) or []),
        primitives=list(getattr(result, "primitives", []) or []),
        medial_axis_raw=list(getattr(result, "medial_axis_raw", []) or []),
        coarse_visibility_path=list(getattr(result, "coarse_visibility_path", []) or []),
        corridor_polygon=getattr(result, "corridor_polygon", None),
        distance_transform=getattr(result, "distance_transform", None),
        dt_origin_mm=getattr(result, "dt_origin_mm", None),
        dt_res_mm=getattr(result, "dt_res_mm", None),
        raw_raster_path=list(getattr(result, "raw_raster_path", []) or []),
    )
    bank_png = render_banking_profile(
        centerline=path,
        png_path=output_dir / "banking_profile.png",
        banking_arcs=list(getattr(result, "banking_arcs", []) or []),
    )
    if bank_png is not None:
        print(f"      wrote      {bank_png}")
    print(f"      wrote      {top_png}")

    if checkpoint_top_only:
        print("[✓] Checkpoint: stopping before posts / STL / DXF.")
        return 0

    t = time.time()
    posts = place_posts(path, segment_length_mm=segment_length, footprint=footprint)
    specs = compute_segments(path, posts)
    print(f"[3/6] posts:     {len(posts)} on-wood, {len(specs)} segments "
          f"(max {max(s.length_mm for s in specs):.1f} mm) in {time.time()-t:.2f}s")

    t = time.time()
    dxf_path = write_base_dxf(
        output_dir / "base.dxf",
        footprint=footprint,
        posts=posts,
        centerline=path,
        parameters={
            "ball_diameter_mm": ball_diameter,
            "start_height_mm": start_height,
            "end_height_mm": end_height,
            "wall_offset_mm": wall_offset,
            "corner_radius_mm": corner_radius,
            "lap_count": lap_count,
            "segment_length_mm": segment_length,
        },
    )
    print(f"[4/6] wrote      {dxf_path} in {time.time()-t:.2f}s")

    cut_list_path = write_cut_list_csv(output_dir / "cut_list.csv", posts=posts)
    print(f"[5/6] wrote      {cut_list_path}")

    if skip_stl:
        print("[6/6] (--no-stl) skipped segment STL export")
    else:
        t = time.time()
        files = export_segments_stl(
            path=path,
            specs=specs,
            ball_diameter=ball_diameter,
            output_dir=output_dir,
        )
        print(f"[6/6] exported  {len(files)} STL segments in {time.time()-t:.2f}s")

    t = time.time()
    png = render_preview(
        footprint=footprint,
        centerline=path,
        posts=posts,
        ball_diameter=ball_diameter,
        png_path=output_dir / "preview.png",
    )
    print(f"      wrote      {png} in {time.time()-t:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

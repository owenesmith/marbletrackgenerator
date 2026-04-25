"""Flask web app: footprint drawer + Three.js 3D preview + pipeline runner."""
from __future__ import annotations

import threading
import time
import traceback
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from shapely.errors import GEOSException

from ..demo_shapes import build_octagonal_u_footprint
from ..errors import FootprintTooLargeError, PathGenerationError, SegmentTooLargeError
from ..export_dxf import write_base_dxf, write_cut_list_csv
from ..footprint import Footprint
from ..paths.perimeter import generate_perimeter_path
from ..posts import compute_segments, place_posts
from ..preview import render_preview, render_top_view
from ..segments import export_segments_stl
from .preview_data import build_preview_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "output"


def create_app(output_dir: Path | None = None) -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["OUTPUT_DIR"] = Path(output_dir or DEFAULT_OUTPUT)
    app.config["OUTPUT_DIR"].mkdir(parents=True, exist_ok=True)

    _generate_lock = threading.Lock()

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/generate", methods=["POST"])
    def api_generate():
        if not _generate_lock.acquire(blocking=False):
            return jsonify(error="Another generate is already running"), 429
        try:
            payload = request.get_json(force=True)
            result = _run_pipeline(payload, app.config["OUTPUT_DIR"])
            return jsonify(result)
        except (
            FootprintTooLargeError,
            PathGenerationError,
            SegmentTooLargeError,
            ValueError,
            GEOSException,
        ) as e:
            return jsonify(error=str(e)), 400
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return jsonify(error=f"Internal error: {e}"), 500
        finally:
            _generate_lock.release()

    @app.route("/api/demo")
    def api_demo():
        return jsonify(_demo_payload())

    @app.route("/api/download/<path:filename>")
    def api_download(filename):
        outdir = app.config["OUTPUT_DIR"]
        return send_from_directory(outdir, filename, as_attachment=False)

    @app.route("/api/files")
    def api_files():
        outdir: Path = app.config["OUTPUT_DIR"]
        files = []
        if outdir.exists():
            for p in sorted(outdir.iterdir()):
                if p.is_file():
                    files.append({"name": p.name, "size": p.stat().st_size})
        return jsonify(files=files)

    return app


def _run_pipeline(payload: dict, output_dir: Path) -> dict:
    # ---- validation ---------------------------------------------------------
    fp_verts = _coerce_vertex_list(payload.get("footprint_vertices"))
    if len(fp_verts) < 3:
        raise ValueError("Footprint needs at least 3 vertices")

    start_xy_raw = payload.get("start_xy") or payload.get("start_point")
    end_xy_raw = payload.get("end_xy") or payload.get("end_point")
    if not start_xy_raw or not end_xy_raw:
        raise ValueError("start and end points are required — place both markers on the canvas")
    start_point = (float(start_xy_raw[0]), float(start_xy_raw[1]))
    end_point = (float(end_xy_raw[0]), float(end_xy_raw[1]))

    ball_diameter = float(payload.get("ball_diameter_mm", 44.0))
    start_height = float(payload.get("start_height_mm", 300.0))
    end_height = float(payload.get("end_height_mm", 20.0))
    wall_offset = float(payload.get("wall_offset_mm", 40.0))
    corner_radius = float(payload.get("corner_radius_mm", 60.0))
    lap_count = int(payload.get("lap_count", 1))
    segment_length = float(payload.get("segment_length_mm", 50.0))
    skip_stl = bool(payload.get("skip_stl", False))

    # ---- pipeline -----------------------------------------------------------
    footprint = Footprint(fp_verts)

    t0 = time.time()
    perim = generate_perimeter_path(
        footprint,
        start_point=start_point,
        end_point=end_point,
        start_height=start_height,
        end_height=end_height,
        wall_offset_mm=wall_offset,
        lap_count=lap_count,
        corner_radius_mm=corner_radius,
    )
    path = perim.path
    posts = place_posts(path, segment_length_mm=segment_length, footprint=footprint)
    specs = compute_segments(path, posts)

    # Clean stale STLs from a previous run.
    for stale in output_dir.glob("segment_*.stl"):
        stale.unlink()

    # Top-down sanity check is cheap and useful.
    render_top_view(
        footprint=footprint,
        centerline=path,
        png_path=output_dir / "preview_top.png",
        inset_ring=perim.inset_ring,
        start_point=start_point,
        end_point=end_point,
        wall_offset_mm=wall_offset,
    )

    write_base_dxf(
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
    write_cut_list_csv(output_dir / "cut_list.csv", posts=posts)

    if not skip_stl:
        export_segments_stl(
            path=path, specs=specs, ball_diameter=ball_diameter,
            output_dir=output_dir,
        )

    render_preview(
        footprint=footprint,
        centerline=path,
        posts=posts,
        ball_diameter=ball_diameter,
        png_path=output_dir / "preview.png",
    )

    elapsed = time.time() - t0

    preview = build_preview_data(
        footprint=footprint,
        centerline=path,
        posts=posts,
        specs=specs,
        ball_diameter=ball_diameter,
        inset_ring=perim.inset_ring,
        start_point=start_point,
        end_point=end_point,
    )

    files = []
    for p in sorted(output_dir.iterdir()):
        if p.is_file():
            files.append({"name": p.name, "size": p.stat().st_size})

    return {
        "ok": True,
        "elapsed_s": round(elapsed, 2),
        "preview": preview,
        "files": files,
    }


def _coerce_vertex_list(raw) -> list[tuple[float, float]]:
    if raw is None:
        return []
    verts: list[tuple[float, float]] = []
    for v in raw:
        if isinstance(v, dict):
            verts.append((float(v["x"]), float(v["y"])))
        else:
            verts.append((float(v[0]), float(v[1])))
    return verts


def _demo_payload() -> dict:
    """Octagonal U from six equal-width 100 mm planks mitered at 22.5°.
    Start / end are auto-detected by the path generator."""
    verts, plank_widths = build_octagonal_u_footprint(
        plank_width=100.0, bottom_half_width=100.0, arm_height=300.0,
    )
    print(f"[/api/demo] Loaded octagonal U, plank widths: "
          f"{[round(w, 2) for w in plank_widths]}")
    return {
        "footprint_vertices": [[float(x), float(y)] for (x, y) in verts],
        "ball_diameter_mm": 44.0,
        "start_height_mm": 300.0,
        "end_height_mm": 20.0,
        "wall_offset_mm": 6.35,        # 1/4 inch — the only real mechanical clearance
        "lap_count": 1,
        "segment_length_mm": 50.0,
    }


def main(host: str = "127.0.0.1", port: int = 5173, open_browser: bool = True) -> int:
    app = create_app()
    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"\n  Marble Track Generator — web UI running at {url}")
    print("  Press Ctrl+C to stop.\n")
    app.run(host=host, port=port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Render a 3D preview of the base, dowels, and track using matplotlib.

We force the ``Agg`` backend so this module works from any thread — the Flask
worker runs requests off the main thread, and macOS's default GUI backend
crashes outside the main thread. PNG output doesn't need a GUI backend anyway.
"""
from __future__ import annotations

import math
from pathlib import Path as _FPath
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from .footprint import Footprint
from .paths.base import Path3D
from .posts import Post

_FACE_WOOD = "#f3e0b5"
_RAIL_COLOR = "#2e7d32"
_DOWEL_COLOR = "#8e6f3e"


def render_banking_profile(
    centerline: Path3D,
    png_path: _FPath,
    *,
    banking_arcs: list[dict] | None = None,
    max_bank_deg: float = 30.0,
) -> _FPath | None:
    """Save a 1-D plot of bank angle (y, degrees) vs arc length (x, mm).

    Returns ``None`` if the path has no banking profile attached.
    """
    profile = centerline.banking_profile
    if profile is None or profile.size == 0:
        return None
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(profile[:, 0], profile[:, 1], color="#2e7d32", lw=1.8, label="bank(s)")
    ax.axhline(0, color="#888", lw=0.6)
    ax.axhline(+max_bank_deg, color="#c62828", lw=0.5, ls=":", label=f"±{max_bank_deg:g}° clamp")
    ax.axhline(-max_bank_deg, color="#c62828", lw=0.5, ls=":")

    if banking_arcs:
        for a in banking_arcs:
            ax.axvspan(a["s_a"], a["s_b"], color="#ffecb3", alpha=0.55)
            ax.axvline(a["s_a"] - a["runoff_length"], color="#888", lw=0.4, ls="--")
            ax.axvline(a["s_b"] + a["runoff_length"], color="#888", lw=0.4, ls="--")

    ax.set_xlabel("arc length s (mm)")
    ax.set_ylabel("bank angle (deg)")
    ax.set_title(
        f"banking profile — path {centerline.length():.0f} mm, "
        f"{len(banking_arcs) if banking_arcs else 0} arc(s)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    return png_path


def render_top_view(
    footprint: Footprint,
    centerline: Path3D,
    png_path: _FPath,
    *,
    inset_ring=None,  # shapely LineString (optional)
    start_point: tuple[float, float] | None = None,
    end_point: tuple[float, float] | None = None,
    wall_offset_mm: float | None = None,
    control_polygon: list[tuple[float, float]] | None = None,
    primitives: list | None = None,
    medial_axis_raw: list[tuple[float, float]] | None = None,
    coarse_visibility_path: list[tuple[float, float]] | None = None,
    corridor_polygon=None,  # shapely Polygon
    distance_transform=None,       # 2-D numpy array in mm, or None
    dt_origin_mm: tuple[float, float] | None = None,
    dt_res_mm: float | None = None,
    raw_raster_path: list[tuple[float, float]] | None = None,
) -> _FPath:
    """2D top-down sanity-check plot: footprint outline (solid brown), inset
    offset ring (dashed gray), Chaikin control polygon (red dashed + dots)
    when provided, generated path centerline (solid green), start/end markers.
    Saved to ``png_path``.
    """
    pts = centerline.points
    print(f"[render_top_view] Rendered path: {len(pts)} points, "
          f"first={tuple(round(v, 1) for v in pts[0])}, "
          f"last={tuple(round(v, 1) for v in pts[-1])}")

    fig, ax = plt.subplots(figsize=(9, 7))

    fp_coords = np.array(list(footprint.polygon.exterior.coords))
    ax.fill(fp_coords[:, 0], fp_coords[:, 1],
            facecolor="#f3e0b5", edgecolor="#9a6a2a", lw=2.2, alpha=0.75,
            label="Footprint")

    # Distance-transform heatmap (light blue = far from walls = preferred).
    if distance_transform is not None and dt_origin_mm is not None and dt_res_mm is not None:
        dt = np.asarray(distance_transform, dtype=float)
        ox, oy = dt_origin_mm
        rows, cols = dt.shape
        extent = (ox, ox + cols * dt_res_mm, oy, oy + rows * dt_res_mm)
        masked = np.ma.masked_where(dt <= 0.01, dt)
        ax.imshow(
            masked, extent=extent, origin="lower",
            cmap="Blues", alpha=0.55, zorder=1.5, aspect="equal",
            interpolation="bilinear",
        )

    if inset_ring is not None:
        xs, ys = inset_ring.xy
        ax.plot(xs, ys, color="#777", lw=1.1, ls=(0, (5, 4)),
                label=f"Inset ring (−{wall_offset_mm:.0f} mm)" if wall_offset_mm else "Inset ring")

    # Raw medial axis (legacy preset), shown if the caller still emits it.
    if medial_axis_raw and len(medial_axis_raw) >= 2:
        ma = np.asarray(medial_axis_raw, dtype=float)
        ax.plot(ma[:, 0], ma[:, 1], color="#7a3fbf", lw=0.9, alpha=0.75,
                label=f"Medial axis raw ({len(ma)} pts)")

    # Safe corridor (footprint inset by min_wall_clearance).
    if corridor_polygon is not None and not corridor_polygon.is_empty:
        cx, cy = corridor_polygon.exterior.xy
        ax.plot(list(cx), list(cy), color="#555", lw=1.0, ls=(0, (2, 3)),
                label="Corridor (≥ wall clearance)")

    # Raw widest-path raster polyline (lots of 5 mm pixel steps), thin gray.
    if raw_raster_path and len(raw_raster_path) >= 2:
        rr = np.asarray(raw_raster_path, dtype=float)
        ax.plot(rr[:, 0], rr[:, 1], color="#4a4a4a", lw=0.6, alpha=0.5,
                label=f"Widest raster path ({len(rr)} px)")

    # Simplified (Douglas-Peucker) polyline — dashed purple, the control
    # points that become straights + arcs downstream.
    if coarse_visibility_path and len(coarse_visibility_path) >= 2:
        cv = np.asarray(coarse_visibility_path, dtype=float)
        ax.plot(cv[:, 0], cv[:, 1], color="#7a3fbf", lw=1.2, ls=(0, (6, 4)),
                alpha=0.95, label=f"Simplified polyline ({len(cv)} pts)")
        ax.plot(cv[:, 0], cv[:, 1], marker="o", linestyle="None",
                color="#7a3fbf", ms=4, mec="white", mew=0.8)

    if control_polygon is not None and len(control_polygon) >= 2:
        cp = np.asarray(control_polygon, dtype=float)
        ax.plot(cp[:, 0], cp[:, 1], color="#c62828", lw=1.0, ls=(0, (4, 3)),
                alpha=0.9, label=f"Control polygon ({len(cp)} pts)")
        ax.plot(cp[:, 0], cp[:, 1], marker="o", linestyle="None",
                color="#c62828", ms=6, mec="white", mew=1.2)
        for i, (x, y) in enumerate(cp):
            ax.annotate(f"{i}", (x, y), xytext=(6, 6),
                        textcoords="offset points", color="#c62828",
                        fontsize=8, fontweight="bold")

    # Tangent points (blue) + arc centers (gray crosses), if primitives given.
    if primitives:
        tangent_pts = []
        arc_centers = []
        for prim in primitives:
            if getattr(prim, "kind", None) == "arc":
                tangent_pts.append(prim.start)
                tangent_pts.append(prim.end)
                arc_centers.append(prim.center)
        if tangent_pts:
            tp = np.asarray(tangent_pts, dtype=float)
            ax.plot(tp[:, 0], tp[:, 1], marker="o", linestyle="None",
                    color="#1976d2", ms=6, mec="white", mew=1.0,
                    label=f"Tangent points ({len(tp)})")
        if arc_centers:
            ac = np.asarray(arc_centers, dtype=float)
            ax.plot(ac[:, 0], ac[:, 1], marker="+", linestyle="None",
                    color="#444", ms=11, mew=1.4,
                    label=f"Arc centers ({len(ac)})")

    ax.plot(pts[:, 0], pts[:, 1], color="#2e7d32", lw=2.4,
            label=f"Path ({len(pts)} pts)")

    if start_point is not None:
        ax.plot([start_point[0]], [start_point[1]], marker="o",
                color="#2e7d32", ms=13, mec="white", mew=2, label="Start")
    if end_point is not None:
        ax.plot([end_point[0]], [end_point[1]], marker="o",
                color="#c62828", ms=13, mec="white", mew=2, label="End")

    # CNC envelope dotted reference.
    import matplotlib.patches as mp
    cnc = mp.Rectangle((0, 0), 711.2, 711.2, fill=False,
                       edgecolor="#aaa", ls=":", lw=1.0)
    ax.add_patch(cnc)

    b = footprint.bounds()
    pad = 40
    ax.set_xlim(b.minx - pad, max(b.maxx, 711.2) + pad)
    ax.set_ylim(b.miny - pad, max(b.maxy, 711.2) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        f"top-down sanity check — path {centerline.length():.0f} mm, "
        f"z {pts[0, 2]:.0f} → {pts[-1, 2]:.0f} mm"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    return png_path


def render_preview(
    footprint: Footprint,
    centerline: Path3D,
    posts: Sequence[Post],
    ball_diameter: float,
    png_path: _FPath,
    show: bool = False,
    max_bank_deg: float = 30.0,
    ribbon_samples: int = 900,
) -> _FPath:
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    # -- base outline at z=0 ------------------------------------------------
    fp_coords = np.array(list(footprint.polygon.exterior.coords))
    _fill_polygon(ax, fp_coords[:, 0], fp_coords[:, 1], z=0.0,
                  facecolor=_FACE_WOOD, edgecolor="#9a6a2a", lw=1.2, alpha=0.9)

    # -- dowels as vertical lines ------------------------------------------
    for p in posts:
        ax.plot(
            [p.x, p.x], [p.y, p.y], [0.0, p.centerline_z],
            color=_DOWEL_COLOR, lw=1.5, alpha=0.9,
        )
        ax.scatter([p.x], [p.y], [0.0], color="black", s=6)

    # -- swept ribbon along centerline -------------------------------------
    s_vals = np.linspace(0.0, centerline.length(), ribbon_samples)
    gap = ball_diameter - 14.0
    half_gap = gap * 0.5
    left = np.zeros((len(s_vals), 3))
    right = np.zeros((len(s_vals), 3))
    for i, s in enumerate(s_vals):
        origin = np.array(centerline.point_at(float(s)))
        t = np.array(centerline.tangent_at(float(s)))
        t_xy = t.copy()
        t_xy[2] = 0.0
        n_xy = np.linalg.norm(t_xy)
        if n_xy < 1e-6:
            normal = np.array([1.0, 0.0, 0.0])
        else:
            t_xy /= n_xy
            normal = np.array([t_xy[1], -t_xy[0], 0.0])
        bank_rad = math.radians(centerline.banking_at(float(s), max_bank_deg=max_bank_deg))
        banked_normal = _rot(normal, t, bank_rad)
        left[i] = origin + half_gap * banked_normal
        right[i] = origin - half_gap * banked_normal
    # Build strip of quads between left and right rails.
    quads = []
    for i in range(len(s_vals) - 1):
        quads.append([left[i], right[i], right[i + 1], left[i + 1]])
    poly = Poly3DCollection(quads, facecolors=_RAIL_COLOR, edgecolors="none", alpha=0.6)
    ax.add_collection3d(poly)
    # Rails as bright lines for visibility.
    ax.plot(left[:, 0], left[:, 1], left[:, 2], color="#1b5e20", lw=1.2)
    ax.plot(right[:, 0], right[:, 1], right[:, 2], color="#1b5e20", lw=1.2)

    # Start/end markers.
    p0 = centerline.point_at(0.0)
    pN = centerline.point_at(centerline.length())
    ax.scatter([p0[0]], [p0[1]], [p0[2]], color="#1976d2", s=60, label=f"start z={p0[2]:.0f}")
    ax.scatter([pN[0]], [pN[1]], [pN[2]], color="#c62828", s=60, label=f"end z={pN[2]:.0f}")

    # Axes & cosmetics
    b = footprint.bounds()
    pad = 30
    ax.set_xlim(b.minx - pad, b.maxx + pad)
    ax.set_ylim(b.miny - pad, b.maxy + pad)
    ax.set_zlim(0, max(p0[2], pN[2]) + 50)
    try:
        ax.set_box_aspect((b.width, b.height, (max(p0[2], pN[2]) + 50)))
    except Exception:
        pass
    ax.view_init(elev=28, azim=-62)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.set_title(
        f"marble track preview — {len(posts)} posts, "
        f"{centerline.length():.0f}mm path, ball Ø{ball_diameter:.0f}mm"
    )
    ax.legend(loc="upper right", fontsize=9)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    if show:
        plt.show()
    plt.close(fig)
    return png_path


# ---- helpers ----------------------------------------------------------------


def _fill_polygon(ax, xs, ys, *, z, facecolor, edgecolor, lw, alpha):
    verts = [list(zip(xs, ys, [z] * len(xs)))]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors=edgecolor,
                            linewidths=lw, alpha=alpha)
    ax.add_collection3d(poly)


def _extrude_polygon(ax, xs, ys, z0, z1, *, facecolor, edgecolor, alpha):
    """Draw the sides + top of a prism whose base polygon is (xs, ys) at z=z0."""
    faces = []
    n = len(xs)
    for i in range(n - 1):
        faces.append([
            (xs[i], ys[i], z0),
            (xs[i + 1], ys[i + 1], z0),
            (xs[i + 1], ys[i + 1], z1),
            (xs[i], ys[i], z1),
        ])
    faces.append(list(zip(xs, ys, [z1] * n)))  # top cap
    poly = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor,
                            linewidths=0.6, alpha=alpha)
    ax.add_collection3d(poly)


def _rot(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / max(np.linalg.norm(axis), 1e-12)
    c = math.cos(angle)
    s = math.sin(angle)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)

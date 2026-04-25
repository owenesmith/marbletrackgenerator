"""Perimeter path via visibility-graph feasible route + B-spline smoothing.

A single cubic B-spline is still the final path — the visibility graph only
supplies a *feasible* polyline from which we densify ~20 evenly-spaced guide
control points. Each guide is recentered to the middle of the locally
available corridor width, then splprep fits the smooth curve.

More guide points = the spline has more anchors and can't bow wildly off
course over the long detour around the notch. The centering step pulls the
path away from inside-corner hugging.

Pipeline
--------
1. Auto-detect start / end at the midpoints of the U's arm tops, inset 25 mm.
2. Safe corridor = ``footprint.buffer(-min_wall_clearance_mm)`` (default 6.35 mm).
3. Visibility-graph shortest path from start to end through the corridor
   (``networkx.shortest_path`` on the corridor-vertex-plus-endpoints graph,
   with edges iff the segment is inside the corridor).
4. Densify that feasible polyline to ``GUIDE_TARGET_COUNT`` evenly-spaced points.
5. For each intermediate guide: cast perpendicular rays left and right to the
   corridor boundary, move the guide to the midpoint of the two hits.
6. Fit a cubic B-spline (``scipy.interpolate.splprep``) with
   ``s = len(guides) · 5`` — modest smoothing with many good anchors.
7. Sanity-check every dense spline sample lies in the corridor. If not, retry
   ONCE with 2× guide density. If still outside, raise with coords logged.
8. Uniform arc-length resample at 5 mm; z linear in arc length.
9. Banking from analytic spline curvature (Gaussian-smoothed runoff, existing
   ``compute_banking_profile_from_curvature``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points

from ..errors import PathGenerationError
from ..footprint import Footprint
from .banking import compute_banking_profile_from_curvature
from .base import Path3D

SAMPLE_SPACING_MM = 5.0
ENDPOINT_INSET_MM = 25.0
SPLINE_DENSE_SAMPLES = 500
GUIDE_TARGET_COUNT = 40               # many anchors — spline can't bow far between them
GUIDE_SAFETY_INSET_MM = 15.0          # push feasible vertices this far inside the corridor
MITRE_LIMIT = 10.0
DEFAULT_SMOOTHING_MULTIPLIER = 0.0  # s=0 ⇒ interpolating spline passes through every guide


# --- piecewise primitive stubs (unused by this path, kept for API stability) --


@dataclass(frozen=True)
class Line:
    start: tuple[float, float]
    end: tuple[float, float]
    kind: str = "line"

    @property
    def length(self) -> float:
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])


@dataclass(frozen=True)
class Arc:
    center: tuple[float, float]
    radius: float
    start: tuple[float, float]
    end: tuple[float, float]
    start_angle: float
    end_angle: float
    direction: str
    tangent_length: float
    turn_angle: float
    kind: str = "arc"

    @property
    def sweep(self) -> float:
        return 0.0

    @property
    def length(self) -> float:
        return 0.0


# --- result bundle ----------------------------------------------------------


@dataclass(frozen=True)
class PerimeterResult:
    path: Path3D
    inset_ring: LineString
    projected_start: Point
    projected_end: Point
    wall_offset_mm: float
    direction: int = 0
    control_polygon: list[tuple[float, float]] = field(default_factory=list)
    primitives: list = field(default_factory=list)
    corner_radii: list[float] = field(default_factory=list)
    banking_arcs: list[dict] = field(default_factory=list)
    medial_axis_raw: list[tuple[float, float]] = field(default_factory=list)
    medial_axis_simplified: list[tuple[float, float]] = field(default_factory=list)
    used_fallback: bool = False
    coarse_visibility_path: list[tuple[float, float]] = field(default_factory=list)
    corridor_polygon: Any = None
    smoothness: str = "medium"
    smoothing_factor: float = 0.0
    pullback_iterations: int = 0
    distance_transform: Any = None
    dt_origin_mm: tuple[float, float] = (0.0, 0.0)
    dt_res_mm: float = 5.0
    raw_raster_path: list[tuple[float, float]] = field(default_factory=list)
    feasible_path: list[tuple[float, float]] = field(default_factory=list)


# --- public entry point -----------------------------------------------------


def generate_perimeter_path(
    footprint: Footprint,
    start_height: float,
    end_height: float,
    min_wall_clearance_mm: float = 6.35,
    smoothing_multiplier: float | None = None,
    max_bank_deg: float = 30.0,
    banking_runoff_length_mm: float | None = None,
    lap_count: int = 1,
    # Legacy kwargs — silently ignored.
    start_point: tuple[float, float] | None = None,
    end_point: tuple[float, float] | None = None,
    corner_radius_mm: float = 0.0,
    wall_offset_mm: float | None = None,
    smoothness_iterations: int = 0,
    smoothness: str = "medium",
) -> PerimeterResult:
    _ = start_point, end_point, corner_radius_mm, smoothness_iterations, smoothness
    if wall_offset_mm is not None:
        min_wall_clearance_mm = wall_offset_mm
    if smoothing_multiplier is None:
        smoothing_multiplier = DEFAULT_SMOOTHING_MULTIPLIER

    _validate_inputs(footprint, start_height, end_height, min_wall_clearance_mm, lap_count)

    # 1. Auto-detect endpoints.
    start, end = _auto_detect_endpoints(footprint.polygon, ENDPOINT_INSET_MM)
    print(f"[perimeter] auto-detected start={tuple(round(v, 1) for v in start)}  "
          f"end={tuple(round(v, 1) for v in end)}")

    # 2. Corridor.
    corridor = footprint.polygon.buffer(
        -min_wall_clearance_mm, join_style="mitre", mitre_limit=MITRE_LIMIT
    )
    if corridor.is_empty:
        raise PathGenerationError(
            f"corridor empty — inset by {min_wall_clearance_mm} mm collapses the footprint."
        )
    if corridor.geom_type == "MultiPolygon":
        corridor = max(corridor.geoms, key=lambda g: g.area)
    print(f"[perimeter] corridor area: {corridor.area:.0f} mm², "
          f"exterior {len(list(corridor.exterior.coords)) - 1} vertices")

    if not corridor.covers(Point(start)):
        start = tuple(float(v) for v in nearest_points(corridor, Point(start))[0].coords[0])
    if not corridor.covers(Point(end)):
        end = tuple(float(v) for v in nearest_points(corridor, Point(end))[0].coords[0])

    # 3. Visibility-graph feasible path (on the true corridor).
    feasible = _visibility_shortest_path(corridor, start, end)
    if feasible is None or len(feasible) < 2:
        raise PathGenerationError(
            "No visibility path from start to end through the corridor."
        )
    print(f"[perimeter] feasible path ({len(feasible)} vertices): "
          f"{[(round(x, 1), round(y, 1)) for x, y in feasible]}")

    # 4. Build a guide corridor (extra inset) and push every interior feasible
    # vertex into it. Those vertices sit on reflex corridor corners; Gaussian
    # smoothing would bulge the path into the reflex jut (outside the corridor)
    # unless the polyline sits far enough away from the walls first.
    guide_corridor, guide_inset_mm = _build_guide_corridor(corridor, GUIDE_SAFETY_INSET_MM)
    print(f"[perimeter] guide corridor: inset={guide_inset_mm:.1f} mm, "
          f"area={guide_corridor.area:.0f} mm²")
    feasible_pushed = _push_vertices_into_guide(feasible, guide_corridor)
    print(f"[perimeter] pushed feasible ({len(feasible_pushed)} vertices): "
          f"{[(round(x, 1), round(y, 1)) for x, y in feasible_pushed]}")

    # 5. Densify + Gaussian-smooth. With vertices ~guide_inset_mm off the walls,
    # the smoothed curve has room to round each bend without escaping.
    initial_sigma_mm = max(guide_inset_mm, 5.0)
    smoothed_2d, smoothing_sigma_mm = _gaussian_smooth_inside_corridor(
        feasible_pushed, corridor, initial_sigma_mm=initial_sigma_mm,
    )
    print(f"[perimeter] Gaussian-smoothed path: {len(smoothed_2d)} dense samples, "
          f"sigma={smoothing_sigma_mm:.1f} mm")
    refined_guides = list(feasible_pushed)  # for preview overlay

    # 8. Uniform arc-length resample, z linear.
    path_2d, u_resampled, s_resampled = _arc_length_resample_polyline(
        smoothed_2d, SAMPLE_SPACING_MM,
    )
    total_arc = float(s_resampled[-1])
    print(f"[perimeter] resampled at {SAMPLE_SPACING_MM} mm: {len(path_2d)} points, "
          f"total arc {total_arc:.0f} mm")

    pts_3d = [
        (float(x), float(y),
         float(start_height + (end_height - start_height) * (float(s) / total_arc if total_arc > 0 else 0.0)))
        for (x, y), s in zip(path_2d, s_resampled)
    ]

    outside = [(x, y) for (x, y, _z) in pts_3d if not footprint.polygon.covers(Point(x, y))]
    if outside:
        raise PathGenerationError(
            f"{len(outside)} resampled path points escaped the footprint "
            f"(first at ({outside[0][0]:.1f}, {outside[0][1]:.1f}))."
        )

    path = Path3D(pts_3d)

    # 9. Banking profile from polyline curvature (finite-differenced).
    kappa = _polyline_signed_curvature(path_2d)
    banking_profile = compute_banking_profile_from_curvature(
        arc_lengths_mm=np.asarray(s_resampled, dtype=float),
        curvatures_signed=kappa,
        start_height_mm=start_height,
        end_height_mm=end_height,
        max_bank_deg=max_bank_deg,
        runoff_length_mm=banking_runoff_length_mm,
    )
    path.set_banking_profile(banking_profile)

    print(f"[perimeter] Final Path3D: {len(path.points)} points, "
          f"first=({pts_3d[0][0]:.1f}, {pts_3d[0][1]:.1f}, {pts_3d[0][2]:.1f}), "
          f"last=({pts_3d[-1][0]:.1f}, {pts_3d[-1][1]:.1f}, {pts_3d[-1][2]:.1f})")

    return PerimeterResult(
        path=path,
        inset_ring=LineString(list(corridor.exterior.coords)),
        projected_start=Point(start),
        projected_end=Point(end),
        wall_offset_mm=min_wall_clearance_mm,
        direction=+1,
        control_polygon=list(refined_guides),
        coarse_visibility_path=list(refined_guides),  # preview: dashed purple = final guides
        corridor_polygon=corridor,
        smoothness="medium",
        smoothing_factor=len(refined_guides) * smoothing_multiplier,
        feasible_path=list(feasible),
    )


# --- auto-detect start / end -----------------------------------------------


def _auto_detect_endpoints(
    polygon: Polygon, inset_mm: float
) -> tuple[tuple[float, float], tuple[float, float]]:
    poly = orient(polygon, sign=1.0)
    coords = list(poly.exterior.coords)[:-1]
    if len(coords) < 3:
        raise PathGenerationError("polygon has fewer than 3 vertices")
    max_y = max(y for _, y in coords)
    tol = 0.5
    edges = [
        (coords[i], coords[(i + 1) % len(coords)])
        for i in range(len(coords))
        if abs(coords[i][1] - max_y) <= tol
        and abs(coords[(i + 1) % len(coords)][1] - max_y) <= tol
    ]
    if len(edges) >= 2:
        edges.sort(key=lambda e: 0.5 * (e[0][0] + e[1][0]))
        left_edge, right_edge = edges[0], edges[-1]

        def midpoint_inset(edge):
            a, b = edge
            mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
            dx = b[0] - a[0]; dy = b[1] - a[1]
            L = math.hypot(dx, dy)
            if L < 1e-6:
                return mid
            nx_, ny_ = -dy / L, dx / L
            return (mid[0] + nx_ * inset_mm, mid[1] + ny_ * inset_mm)

        return midpoint_inset(right_edge), midpoint_inset(left_edge)

    print(f"[perimeter] WARN: <2 top-edges at y={max_y:.1f}; using fallback endpoints")
    cx, cy = poly.centroid.x, poly.centroid.y
    best = None; best_d = -1.0
    for i, a in enumerate(coords):
        for j in range(i + 1, len(coords)):
            b = coords[j]
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            if d > best_d:
                best_d = d; best = (a, b)
    if best is None:
        raise PathGenerationError("polygon has no usable vertex pair for fallback endpoints")

    def toward_centroid(pt):
        dx = cx - pt[0]; dy = cy - pt[1]
        L = math.hypot(dx, dy)
        return pt if L < 1e-6 else (pt[0] + inset_mm * dx / L, pt[1] + inset_mm * dy / L)

    return toward_centroid(best[0]), toward_centroid(best[1])


# --- visibility-graph shortest path ----------------------------------------


def _visibility_shortest_path(
    corridor: Polygon,
    start: tuple[float, float],
    end: tuple[float, float],
) -> list[tuple[float, float]] | None:
    """Shortest polyline from ``start`` to ``end`` whose every segment lies
    inside the corridor. Nodes: ``{start, end, corridor exterior vertices}``."""
    nodes: list[tuple[float, float]] = [start, end]
    for x, y in list(corridor.exterior.coords)[:-1]:
        nodes.append((float(x), float(y)))
    for hole in corridor.interiors:
        for x, y in list(hole.coords)[:-1]:
            nodes.append((float(x), float(y)))

    G: "nx.Graph" = nx.Graph()
    for i, pos in enumerate(nodes):
        G.add_node(i, pos=pos)

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a = nodes[i]
            b = nodes[j]
            if a == b:
                continue
            seg = LineString([a, b])
            if corridor.covers(seg):
                dist = math.hypot(a[0] - b[0], a[1] - b[1])
                G.add_edge(i, j, weight=dist)

    if 0 not in G or 1 not in G or not nx.has_path(G, 0, 1):
        return None
    ids = nx.shortest_path(G, 0, 1, weight="weight")
    return [G.nodes[i]["pos"] for i in ids]


# --- guide-point densification + centering ---------------------------------


def _build_centered_guides(
    feasible: list[tuple[float, float]],
    guide_corridor: Polygon,
    n_points: int,
) -> list[tuple[float, float]]:
    """Resample ``feasible`` to ``n_points`` uniform arc-length samples, then
    move each intermediate sample to the midpoint between the guide_corridor
    walls perpendicular to the local path direction. Dedup consecutive
    duplicates that collapse onto a corridor corner."""
    if len(feasible) < 2 or n_points < 3:
        return list(feasible)
    line = LineString(feasible)
    total = line.length
    if total <= 0:
        return list(feasible)
    sampled = [line.interpolate(t * total) for t in np.linspace(0.0, 1.0, n_points)]
    raw = [(float(p.x), float(p.y)) for p in sampled]

    boundary = guide_corridor.boundary
    centered: list[tuple[float, float]] = [raw[0]]
    for i in range(1, len(raw) - 1):
        centered.append(_center_on_corridor(raw[i], raw[i - 1], raw[i + 1], guide_corridor, boundary))
    centered.append(raw[-1])

    # Dedup consecutive near-duplicates (happens when multiple centered points
    # project onto the same corridor corner).
    deduped = [centered[0]]
    for pt in centered[1:]:
        if math.hypot(pt[0] - deduped[-1][0], pt[1] - deduped[-1][1]) > 1e-3:
            deduped.append(pt)
    return deduped


def _center_on_corridor(
    guide: tuple[float, float],
    prev: tuple[float, float],
    nxt: tuple[float, float],
    corridor: Polygon,
    boundary,
) -> tuple[float, float]:
    tx = nxt[0] - prev[0]; ty = nxt[1] - prev[1]
    tn = math.hypot(tx, ty)
    if tn < 1e-6:
        return guide
    tx /= tn; ty /= tn
    # Left and right perpendiculars
    px, py = -ty, tx
    nx_, ny_ = ty, -tx

    def hit(dx: float, dy: float) -> tuple[float, float] | None:
        ray = LineString([guide, (guide[0] + 5000.0 * dx, guide[1] + 5000.0 * dy)])
        inter = ray.intersection(boundary)
        if inter.is_empty:
            return None
        best = None; best_d = float("inf")
        geoms = inter.geoms if hasattr(inter, "geoms") else [inter]
        for g in geoms:
            if g.geom_type == "Point":
                d = math.hypot(g.x - guide[0], g.y - guide[1])
                if 1e-6 < d < best_d:
                    best_d = d
                    best = (float(g.x), float(g.y))
            elif g.geom_type == "LineString":
                # Ray grazes the boundary — take the end closer to the guide.
                for coord in g.coords:
                    d = math.hypot(coord[0] - guide[0], coord[1] - guide[1])
                    if 1e-6 < d < best_d:
                        best_d = d
                        best = (float(coord[0]), float(coord[1]))
        return best

    left = hit(px, py)
    right = hit(nx_, ny_)
    if left is None or right is None:
        return guide

    mid = (0.5 * (left[0] + right[0]), 0.5 * (left[1] + right[1]))
    if corridor.covers(Point(mid)):
        return mid
    proj = nearest_points(corridor, Point(mid))[0]
    return (float(proj.x), float(proj.y))


# --- B-spline fit + corridor validation ------------------------------------


def _build_guide_corridor(
    corridor: Polygon, initial_inset_mm: float,
) -> tuple[Polygon, float]:
    """Inset the corridor further so feasible-path vertices can be pushed
    away from the corridor walls. If ``initial_inset_mm`` collapses the
    corridor, halve until non-empty (or fall back to the corridor itself)."""
    inset = float(initial_inset_mm)
    guide = corridor.buffer(-inset, join_style="mitre", mitre_limit=MITRE_LIMIT)
    while inset > 0.5 and (guide.is_empty or guide.area < 1.0):
        inset *= 0.5
        guide = corridor.buffer(-inset, join_style="mitre", mitre_limit=MITRE_LIMIT)
    if guide.is_empty or guide.area < 1.0:
        return corridor, 0.0
    if guide.geom_type == "MultiPolygon":
        guide = max(guide.geoms, key=lambda g: g.area)
    return guide, inset


def _push_vertices_into_guide(
    feasible: list[tuple[float, float]],
    guide_corridor: Polygon,
) -> list[tuple[float, float]]:
    """Project each interior vertex of ``feasible`` onto ``guide_corridor``.

    Endpoints (index 0 and -1) are left untouched so start / end stay where
    the auto-detector placed them. Near-duplicate consecutive vertices
    (which happen when two adjacent reflex corners project onto the same
    guide-corridor boundary point) are collapsed.
    """
    if len(feasible) <= 2 or guide_corridor.is_empty:
        return list(feasible)
    result: list[tuple[float, float]] = [feasible[0]]
    for v in feasible[1:-1]:
        p = Point(v)
        if guide_corridor.covers(p):
            result.append(v)
            continue
        proj = nearest_points(guide_corridor, p)[0]
        result.append((float(proj.x), float(proj.y)))
    result.append(feasible[-1])
    dedup: list[tuple[float, float]] = [result[0]]
    for pt in result[1:]:
        if math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > 1e-3:
            dedup.append(pt)
    return dedup


def _gaussian_smooth_inside_corridor(
    feasible: list[tuple[float, float]],
    corridor: Polygon,
    *,
    initial_sigma_mm: float = 15.0,
    densify_mm: float = 2.0,
) -> tuple[list[tuple[float, float]], float]:
    """Densely resample ``feasible`` then Gaussian-smooth.

    The caller is expected to have pushed the feasible vertices ~initial_sigma_mm
    off the corridor walls via :func:`_push_vertices_into_guide`; that gives the
    Gaussian bulge headroom to round every bend without escaping the corridor.
    If a sample still escapes we halve sigma and retry. Endpoints are frozen.
    """
    from scipy.ndimage import gaussian_filter1d
    if len(feasible) < 2:
        raise PathGenerationError("feasible path needs ≥2 points")

    line = LineString(feasible)
    total = line.length
    n = max(100, int(total / densify_mm) + 1)
    ts = np.linspace(0.0, 1.0, n)
    pts = [line.interpolate(float(t) * total) for t in ts]
    xs = np.asarray([p.x for p in pts], dtype=float)
    ys = np.asarray([p.y for p in pts], dtype=float)
    sample_spacing = total / (n - 1)

    sigma_mm = float(initial_sigma_mm)
    for attempt in range(6):
        sigma_samples = max(0.5, sigma_mm / sample_spacing)
        sx = gaussian_filter1d(xs, sigma=sigma_samples, mode="nearest")
        sy = gaussian_filter1d(ys, sigma=sigma_samples, mode="nearest")
        sx[0], sy[0] = xs[0], ys[0]
        sx[-1], sy[-1] = xs[-1], ys[-1]

        smoothed = list(zip(sx.tolist(), sy.tolist()))
        outside = [
            (i, p) for i, p in enumerate(smoothed) if not corridor.covers(Point(p))
        ]
        if not outside:
            print(f"[perimeter]   sigma={sigma_mm:.1f} mm: "
                  f"all {len(smoothed)} samples inside corridor")
            return smoothed, sigma_mm
        print(f"[perimeter]   sigma={sigma_mm:.1f} mm: "
              f"{len(outside)}/{len(smoothed)} samples outside corridor "
              f"(first at ({outside[0][1][0]:.1f}, {outside[0][1][1]:.1f}))")
        sigma_mm *= 0.5

    raise PathGenerationError(
        f"Gaussian-smoothed path couldn't be kept inside the corridor even "
        f"down to sigma={sigma_mm:.1f} mm. The feasible polyline has corners "
        f"too sharp for any smooth curve to round without leaving the walkable "
        f"area — increase the footprint or reduce the wall clearance."
    )


# --- polyline resampling / curvature ----------------------------------------


def _arc_length_resample_polyline(
    polyline: list[tuple[float, float]],
    spacing: float = SAMPLE_SPACING_MM,
) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
    xs = np.asarray([p[0] for p in polyline], dtype=float)
    ys = np.asarray([p[1] for p in polyline], dtype=float)
    seg_len = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 0:
        raise PathGenerationError("Smoothed polyline has zero arc length")
    n = max(2, int(total / spacing) + 1)
    s_target = np.linspace(0.0, total, n)
    x_r = np.interp(s_target, cum, xs)
    y_r = np.interp(s_target, cum, ys)
    xy = [(float(x_r[i]), float(y_r[i])) for i in range(n)]
    # Keep parallel array of "u" values for compatibility with the banking
    # caller — u is just the normalised arc length here.
    u_target = s_target / total if total > 0 else s_target
    return xy, u_target, s_target


def _polyline_signed_curvature(polyline: list[tuple[float, float]]) -> np.ndarray:
    """Signed curvature along a polyline via 3-point stencil. Since the
    polyline comes from Gaussian smoothing, finite-difference curvature is
    already smooth — no additional filtering needed beyond the banking
    profile's own Gaussian runoff."""
    xs = np.asarray([p[0] for p in polyline], dtype=float)
    ys = np.asarray([p[1] for p in polyline], dtype=float)
    n = len(xs)
    kappa = np.zeros(n)
    if n < 3:
        return kappa
    for i in range(1, n - 1):
        dx1 = xs[i] - xs[i - 1]
        dy1 = ys[i] - ys[i - 1]
        dx2 = xs[i + 1] - xs[i]
        dy2 = ys[i + 1] - ys[i]
        l1 = math.hypot(dx1, dy1)
        l2 = math.hypot(dx2, dy2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cross = dx1 * dy2 - dy1 * dx2
        # Signed curvature ≈ 2 · cross / (l1 · l2 · (l1+l2)) — Menger's formula.
        kappa[i] = 2.0 * cross / (l1 * l2 * (l1 + l2))
    kappa[0] = kappa[1]
    kappa[-1] = kappa[-2]
    return kappa


# --- validation -------------------------------------------------------------


def _validate_inputs(
    footprint: Footprint,
    start_height: float, end_height: float,
    min_wall_clearance_mm: float,
    lap_count: int,
) -> None:
    if min_wall_clearance_mm <= 0:
        raise PathGenerationError(f"min_wall_clearance_mm must be > 0, got {min_wall_clearance_mm}")
    if lap_count != 1:
        raise PathGenerationError("lap_count > 1 not supported")
    if start_height <= end_height:
        raise PathGenerationError(
            f"start_height ({start_height}) must exceed end_height ({end_height})"
        )
    _ = footprint

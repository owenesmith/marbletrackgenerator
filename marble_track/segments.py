"""3D-printable track-segment generation using build123d.

Each segment is the short track piece between two attachment points. An
attachment point is either a dowel socket (at a post) or a butt joint (for
mid-span splits when the natural post-to-post arc length would exceed the
A1 mini build envelope).

Design choices:
  * Rails: two parallel 4x6mm rounded-rectangle rails, swept along the
    centerline with banking.
  * Variable banking is approximated by sweeping through a handful of
    banked cross-sections (lofted) — good enough for Phase 1.
  * Cross-ribs every RIB_SPACING_MM below the rails to keep the track rigid.
  * End blocks: 15x15 mm blocks with a 6.5mm×8mm dowel socket. The "near"
    face carries a 1.5mm alignment nub; the "far" face carries a matching
    recess so adjacent segments self-register.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path as _FPath
from typing import Sequence

import numpy as np
from build123d import (
    Align,
    Axis,
    Box,
    Compound,
    Cylinder,
    Location,
    Locations,
    Part,
    Plane,
    Polyline,
    Rot,
    Vector,
    export_stl,
    loft,
    sweep,
)
from build123d import RectangleRounded

from .paths.base import Path3D
from .posts import MAX_SEGMENT_LENGTH_MM, SegmentSpec

# ---- dimensions (mm) --------------------------------------------------------

RAIL_WIDTH_MM = 4.0
RAIL_HEIGHT_MM = 6.0
RAIL_CORNER_MM = 0.75  # rounded corner radius

RIB_SPACING_MM = 20.0
RIB_THICKNESS_MM = 2.0
RIB_DEPTH_MM = 3.0  # below the rail tops

END_BLOCK_XY_MM = 15.0     # 15x15 block cross-section
END_BLOCK_HEIGHT_MM = 12.0  # tall enough to contain socket + some meat

DOWEL_SOCKET_DIAM_MM = 6.5   # slight clearance over 1/4" (6.35mm) dowel
DOWEL_SOCKET_DEPTH_MM = 8.0

NUB_DIAM_MM = 3.0  # slightly bigger than 1.5 makes it easier to grip
NUB_HEIGHT_MM = 1.5
NUB_RECESS_DIAM_MM = 3.4  # clearance over nub so it slips in


def segment_dimensions(ball_diameter: float) -> tuple[float, float]:
    """Horizontal gap between rail centerlines and max cross-section width."""
    # Rails sit at ±(ball_diameter − 14)/2, giving ball_diameter − 14 mm gap
    # (30 mm for a 44 mm ball).
    gap = ball_diameter - 14.0
    # Track bounding box width (outer-to-outer of the rails) — useful for end block sizing
    total_width = gap + RAIL_WIDTH_MM
    return gap, total_width


def build_segment(
    path: Path3D,
    spec: SegmentSpec,
    ball_diameter: float,
    max_bank_deg: float = 30.0,
    rail_samples: int = 32,
) -> Compound:
    """Return a build123d ``Compound`` for one track segment, in world coords.

    Banking is sampled ONCE at each end of the segment and linearly
    interpolated across its length. This guarantees adjacent segments share the
    same bank value at their shared butt joint — no visible twist at seams —
    and prevents residual banking jitter inside one segment from amplifying
    through per-sample re-evaluation.
    """
    gap, _ = segment_dimensions(ball_diameter)
    half_gap = gap * 0.5

    # --- 1. Sample banking at the two endpoints ONLY; interpolate within -----
    bank_start = path.banking_at(spec.s_start, max_bank_deg=max_bank_deg)
    bank_end = path.banking_at(spec.s_end, max_bank_deg=max_bank_deg)

    s_values = np.linspace(spec.s_start, spec.s_end, rail_samples)
    stations = []
    for i, s in enumerate(s_values):
        t = (i / (len(s_values) - 1)) if len(s_values) > 1 else 0.0
        bank_interp = bank_start + t * (bank_end - bank_start)
        stations.append(_station(path, float(s), ball_diameter, bank_interp))

    # Inner-rail radius guard: on a filleted corner of radius R, the inner
    # rail radius is R − half_gap. If that drops below ~10 mm the inner rail
    # kinks or self-intersects; log a warning (no auto-adjustment yet).
    _check_inner_rail_radius(path, spec, half_gap)

    # --- 2. Build the two rails by LOFTING banked cross-sections -----------
    # A sweep with a single profile orientation can let build123d's internal
    # frame wander (minimum-torsion / Frenet), producing visible twist on
    # filleted corners. Lofting between an explicit banked cross-section at
    # EACH station guarantees the rail follows the desired banking curve
    # exactly, with no frame drift.
    left_rail = _build_rail_loft(stations, side_sign=+1)
    right_rail = _build_rail_loft(stations, side_sign=-1)

    parts: list[Part] = [left_rail, right_rail]

    # --- 3. Cross-ribs every RIB_SPACING_MM ------------------------------
    span = spec.s_end - spec.s_start
    n_ribs = max(1, int(math.floor(span / RIB_SPACING_MM)))
    # Place ribs centered in the segment so both ends have a bit of clearance.
    leftover = span - n_ribs * RIB_SPACING_MM
    rib_offsets = [leftover * 0.5 + (i + 0.5) * RIB_SPACING_MM for i in range(n_ribs)]
    rib_offsets = [o for o in rib_offsets if 0 < o < span]
    for o in rib_offsets:
        rib = _build_rib(path, spec.s_start + o, ball_diameter, max_bank_deg)
        if rib is not None:
            parts.append(rib)

    # --- 4. End blocks at each end of the segment ------------------------
    start_block = _build_end_block(
        frame=stations[0],
        is_segment_start=True,
    )
    end_block = _build_end_block(
        frame=stations[-1],
        is_segment_start=False,
    )
    parts.extend([start_block, end_block])

    return Compound(children=parts)


def export_segments_stl(
    path: Path3D,
    specs: Sequence[SegmentSpec],
    ball_diameter: float,
    output_dir: _FPath,
    max_bank_deg: float = 30.0,
    rail_samples: int = 16,
) -> list[_FPath]:
    """Build and export one STL file per segment. Returns the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[_FPath] = []
    for spec in specs:
        seg = build_segment(
            path=path,
            spec=spec,
            ball_diameter=ball_diameter,
            max_bank_deg=max_bank_deg,
            rail_samples=rail_samples,
        )
        out_path = output_dir / f"segment_{spec.segment_id:03d}.stl"
        export_stl(seg, str(out_path))
        written.append(out_path)
    return written


# ---- internals --------------------------------------------------------------


@dataclass(frozen=True)
class _Frame:
    """Local coordinate frame at an arc-length station."""

    s: float
    origin: np.ndarray         # centerline XYZ
    tangent: np.ndarray        # unit forward in XYZ
    normal: np.ndarray         # unit right in XY (before banking)
    up: np.ndarray             # world-up reference (+Z)
    bank_deg: float            # banking rotation about tangent

    @property
    def banked_normal(self) -> np.ndarray:
        # Rotate the horizontal normal about the tangent by the bank angle.
        return _rotate_about(self.normal, self.tangent, math.radians(self.bank_deg))

    @property
    def banked_up(self) -> np.ndarray:
        return _rotate_about(self.up, self.tangent, math.radians(self.bank_deg))

    @property
    def left_rail_top(self) -> np.ndarray:
        gap_half = self._half_gap  # injected at construction
        return self.origin + gap_half * self.banked_normal

    @property
    def right_rail_top(self) -> np.ndarray:
        gap_half = self._half_gap
        return self.origin - gap_half * self.banked_normal


def _station(path: Path3D, s: float, ball_diameter: float, bank_deg: float) -> _Frame:
    """Build a local frame at arc s using an EXPLICIT bank_deg.

    Banking is now supplied by the caller (linearly interpolated from the
    segment endpoints) rather than re-queried per sample. This keeps segment
    seams continuous and avoids amplifying noise inside one segment.
    """
    origin = np.array(path.point_at(s))
    t = np.array(path.tangent_at(s))
    t_xy = t.copy()
    t_xy[2] = 0.0
    if np.linalg.norm(t_xy) < 1e-6:
        t_xy = np.array([1.0, 0.0, 0.0])
    t_xy /= np.linalg.norm(t_xy)
    # Right-hand normal in XY: rotate tangent_xy by -90° about +Z. Rails are
    # placed perpendicular to the 2D direction of travel using this normal.
    normal = np.array([t_xy[1], -t_xy[0], 0.0])
    up = np.array([0.0, 0.0, 1.0])
    frame = _Frame(
        s=s,
        origin=origin,
        tangent=t / max(np.linalg.norm(t), 1e-9),
        normal=normal,
        up=up,
        bank_deg=bank_deg,
    )
    gap = ball_diameter - 14.0
    object.__setattr__(frame, "_half_gap", gap * 0.5)
    return frame


def _check_inner_rail_radius(
    path: Path3D, spec: SegmentSpec, half_gap: float,
    min_inner_radius_mm: float = 10.0,
    probe_samples: int = 9,
) -> None:
    """Probe curvature inside the segment; warn if the inner rail would kink.

    On a corner of centerline radius R, the outer rail sits at R + half_gap and
    the inner at R − half_gap. If R − half_gap < ``min_inner_radius_mm`` the
    inner rail pinches and the printed track will self-intersect.
    """
    import logging
    log = logging.getLogger(__name__)
    s_values = np.linspace(spec.s_start, spec.s_end, probe_samples)
    worst = None
    for s in s_values:
        kappa = path.curvature_at(float(s))
        if kappa <= 1e-9:
            continue
        r_center = 1.0 / kappa
        r_inner = r_center - half_gap
        if worst is None or r_inner < worst:
            worst = r_inner
    if worst is not None and worst < min_inner_radius_mm:
        log.warning(
            "segment %d: inner-rail radius %.1f mm < %.1f mm threshold; "
            "corner is too tight for this rail gap. Consider increasing "
            "corner_radius_mm or shrinking rail_gap.",
            spec.segment_id, worst, min_inner_radius_mm,
        )


def _build_rail_loft(stations: Sequence[_Frame], side_sign: int) -> Part:
    """Build one rail as a loft of rounded-rectangle cross-sections placed at
    each station with the station's LOCAL banked frame.

    For each station:
      - The rail top surface sits at ``origin + side_sign * half_gap * banked_normal``
        (the ball rolls on this top surface, half_gap mm from the centerline).
      - The cross-section is 4 mm wide (along ``banked_normal``) × 6 mm tall
        (along ``banked_up``), so it hangs below the rail top surface.

    Lofting between these cross-sections produces a rail whose orientation is
    driven by the station frames — not by build123d's own sweep-frame heuristic
    — and therefore inherits the smoothed banking directly.
    """
    sections = []
    for st in stations:
        half_gap = st._half_gap
        rail_top = st.origin + side_sign * half_gap * st.banked_normal
        # Place the cross-section CENTRE half a rail-height below the top so
        # that the rectangle's top edge lies on the rolling surface.
        rail_centre = rail_top - (RAIL_HEIGHT_MM * 0.5) * st.banked_up
        plane = Plane(
            origin=(float(rail_centre[0]), float(rail_centre[1]), float(rail_centre[2])),
            x_dir=(float(st.banked_normal[0]), float(st.banked_normal[1]), float(st.banked_normal[2])),
            z_dir=(float(st.tangent[0]), float(st.tangent[1]), float(st.tangent[2])),
        )
        # RectangleRounded(width, height, r): width along plane-x (banked_normal),
        # height along plane-y (= tangent × banked_normal, orthogonal in-plane axis).
        sections.append(
            plane * RectangleRounded(RAIL_WIDTH_MM, RAIL_HEIGHT_MM, RAIL_CORNER_MM)
        )
    return loft(sections)


def _build_rib(
    path: Path3D, s: float, ball_diameter: float, max_bank_deg: float
) -> Part | None:
    gap, _ = segment_dimensions(ball_diameter)
    frame = _station(path, s, ball_diameter, max_bank_deg)
    # A thin box spanning between the two rails, riding beneath the rail tops
    # by RIB_DEPTH_MM so the ball rolls on the rails without touching ribs.
    rib_length = gap - RAIL_WIDTH_MM  # inside-to-inside
    if rib_length <= 0:
        return None
    t = frame.tangent
    up = frame.banked_up
    normal = frame.banked_normal
    # Build the rib in its local frame then locate it.
    plane = Plane(
        origin=tuple(float(v) for v in (frame.origin - up * (RIB_DEPTH_MM * 0.5 + RAIL_HEIGHT_MM * 0.5))),
        x_dir=tuple(float(v) for v in normal),
        z_dir=tuple(float(v) for v in t),
    )
    box = plane * Box(rib_length, RIB_THICKNESS_MM, RIB_DEPTH_MM,
                      align=(Align.CENTER, Align.CENTER, Align.CENTER))
    return box


def _build_end_block(frame: _Frame, is_segment_start: bool) -> Part:
    """Box with a dowel socket and an alignment feature on the outboard face.

    The outboard face points along the segment tangent away from the segment
    (so the block butts against its neighbor's inboard face).
    """
    # Orient the block's local frame with +Z = world-up reference,
    # +Y = track-forward tangent, +X = cross-track.
    t = frame.tangent
    up = frame.up  # use world up for end blocks (stable, simpler)
    normal = np.cross(up, t)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-6:
        normal = np.array([1.0, 0.0, 0.0])
    else:
        normal /= n_norm
    # Recompute orthogonal tangent projected to horizontal.
    t_horiz = np.cross(normal, up)
    if np.linalg.norm(t_horiz) < 1e-6:
        t_horiz = t
    else:
        t_horiz = t_horiz / np.linalg.norm(t_horiz)

    plane = Plane(
        origin=tuple(float(v) for v in frame.origin),
        x_dir=tuple(float(v) for v in normal),
        z_dir=tuple(float(v) for v in up),
    )
    # Block centered at the centerline (XY) with its base at world z = origin_z - END_BLOCK_HEIGHT_MM/2,
    # so the dowel socket opens downward toward the base.
    block = plane * Box(
        END_BLOCK_XY_MM, END_BLOCK_XY_MM, END_BLOCK_HEIGHT_MM,
        align=(Align.CENTER, Align.CENTER, Align.CENTER),
    )
    socket = plane * Cylinder(
        radius=DOWEL_SOCKET_DIAM_MM * 0.5,
        height=DOWEL_SOCKET_DEPTH_MM + 0.2,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).locate(Location((0, 0, -END_BLOCK_HEIGHT_MM * 0.5 - 0.1)))
    block = block - socket

    # Alignment nub (segment_start = True) or recess (False) on the outboard face.
    # Outboard face direction = +tangent for segment END, −tangent for segment START.
    outward = t_horiz if not is_segment_start else -t_horiz

    feature_center_offset = END_BLOCK_XY_MM * 0.5  # face lies at +/- this along tangent
    # Nub/recess centered vertically, on the outboard face.
    feature_plane = Plane(
        origin=tuple(float(v) for v in (frame.origin + outward * feature_center_offset)),
        x_dir=tuple(float(v) for v in normal),
        z_dir=tuple(float(v) for v in outward),  # cylinder axis = outward
    )
    if is_segment_start:
        # Recess: subtract a small cylinder from the face.
        recess = feature_plane * Cylinder(
            radius=NUB_RECESS_DIAM_MM * 0.5,
            height=NUB_HEIGHT_MM + 0.1,
            align=(Align.CENTER, Align.CENTER, Align.MAX),
        )
        block = block - recess
    else:
        nub = feature_plane * Cylinder(
            radius=NUB_DIAM_MM * 0.5,
            height=NUB_HEIGHT_MM,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        block = block + nub

    return block


def _rotate_about(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation of ``v`` about unit vector ``axis`` by ``angle`` radians."""
    k = axis / max(np.linalg.norm(axis), 1e-12)
    c = math.cos(angle)
    s = math.sin(angle)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)

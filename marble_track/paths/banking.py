"""Explicit banking-profile construction along arc length.

Banking is a 1D function of arc length ``bank(s)``, computed once at path
generation time from the primitive structure (which arcs live where) rather
than from local curvature at each sample. A curvature-driven approach can't
give a controllable transition length because curvature is locally zero on a
straight and jumps instantly at a tangent point — the rails would either
ramp too fast or require a very wide smoother that blurs the profile.

Construction is two stages.

1. **Target banking per primitive.** Straights target 0°. Arcs target
   ``atan(v² / (g·r))`` clamped to ``max_bank_deg``, with
   ``v² = 2·g·drop_remaining`` where drop_remaining is taken at the arc
   midpoint.

2. **Runoff smoothing.** Each arc with target θ owns a runoff length L_runoff
   on each side that extends into the adjacent straight. The schedule is

       ramp 0 → θ   over [s_a − L_runoff, s_a]   (quintic smootherstep)
       hold θ       over [s_a, s_b]               (arc itself)
       ramp θ → 0   over [s_b, s_b + L_runoff]    (into the next straight)

   with overlap handling when two arcs' runoffs collide:

   - If the straight between arcs is shorter than ``2·L_runoff``, each side's
     runoff is clipped to half the straight — the profile crosses through
     zero at the midpoint (a single point, not a flat region).
   - If the straight is shorter than ``MERGE_STRAIGHT_THRESHOLD_MM`` (50 mm),
     the two arcs are connected by a single ``θ_i → θ_{i+1}`` smootherstep
     with no zero crossing. This naturally handles back-to-back S-curves.

Generality contract: a primitive needs to expose an arc-length range and
a target bank to participate. Any future curve type (clothoid, helix section,
piecewise spline) plugs in by reporting these two numbers.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

G_MM_PER_S2 = 9806.65
RUNOFF_MIN_MM = 150.0                   # shortest allowed default runoff
MERGE_STRAIGHT_THRESHOLD_MM = 50.0      # below this, arcs merge (no zero cross)
PROFILE_TABLE_SPACING_MM = 5.0          # samples per row of the lookup table


# --- smoothing kernels ------------------------------------------------------


def smoothstep(t: float) -> float:
    """Cubic smoothstep. C¹ at both ends, t clamped to [0, 1]."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t: float) -> float:
    """Quintic smootherstep. C² at both ends — zero first- AND second-derivative
    at t=0 and t=1 → no perceptible "snap" at the start or end of a roll."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _lerp_smooth(a: float, b: float, t: float) -> float:
    return a + (b - a) * smootherstep(t)


# --- defaults --------------------------------------------------------------


def default_runoff_length_mm(target_bank_deg: float) -> float:
    """``max(150 mm, |target| × 10 mm per degree)``. 20° → 200 mm, 30° → 300 mm."""
    return max(RUNOFF_MIN_MM, abs(target_bank_deg) * 10.0)


def arc_target_bank_deg(
    radius_mm: float,
    drop_remaining_mm: float,
    max_bank_deg: float,
    direction_sign: int,
    g: float = G_MM_PER_S2,
) -> float:
    """Signed target bank in degrees for an arc.

    ``direction_sign`` = ``+1`` if Rodrigues rotation about +tangent should be
    positive to raise the outer rail (i.e. CW-from-walker turns), ``-1`` for
    CCW turns where the outer rail is on the +normal side and wants a negative
    Rodrigues rotation.
    """
    if radius_mm <= 0:
        return 0.0
    v2 = 2.0 * g * max(0.0, drop_remaining_mm)
    theta_rad = math.atan(v2 / (g * radius_mm))
    theta_deg = min(max_bank_deg, math.degrees(theta_rad))
    return float(direction_sign) * theta_deg


# --- public: build the 1D lookup table -------------------------------------


def compute_banking_profile(
    arcs: list[dict[str, Any]],
    total_length_mm: float,
    table_spacing: float = PROFILE_TABLE_SPACING_MM,
) -> np.ndarray:
    """Return an ``(N, 2)`` ndarray of ``(arc_length_mm, bank_deg)`` for
    ``s ∈ [0, total_length_mm]`` at ``table_spacing`` spacing.

    ``arcs`` is a list of dicts::

        {"s_a": float, "s_b": float, "target_bank_deg": float, "runoff_length": float}

    where ``s_a < s_b`` (entry / exit tangent-point arc-length positions in
    the *full-path* frame, i.e. including any lead-in offset). Arcs must be
    non-overlapping and sorted by ``s_a``.
    """
    arcs = sorted(arcs, key=lambda a: a["s_a"])
    n = max(2, int(total_length_mm / table_spacing) + 1)
    s_grid = np.linspace(0.0, total_length_mm, n)
    bank_grid = np.array(
        [_evaluate_bank(float(s), arcs, total_length_mm) for s in s_grid]
    )
    return np.column_stack([s_grid, bank_grid])


def _evaluate_bank(s: float, arcs: list[dict], total_length: float) -> float:
    # Case 1: inside an arc → hold at target.
    for a in arcs:
        if a["s_a"] <= s <= a["s_b"]:
            return float(a["target_bank_deg"])

    # Case 2: find prev / next arc (or fall back to virtual zero anchors at
    # the path endpoints).
    prev_arc = None
    next_arc = None
    for a in arcs:
        if a["s_b"] < s:
            if prev_arc is None or a["s_b"] > prev_arc["s_b"]:
                prev_arc = a
        elif a["s_a"] > s:
            if next_arc is None or a["s_a"] < next_arc["s_a"]:
                next_arc = a

    if prev_arc is not None:
        s_left = prev_arc["s_b"]
        theta_left = float(prev_arc["target_bank_deg"])
        L_left = float(prev_arc["runoff_length"])
    else:
        s_left = 0.0
        theta_left = 0.0
        L_left = RUNOFF_MIN_MM

    if next_arc is not None:
        s_right = next_arc["s_a"]
        theta_right = float(next_arc["target_bank_deg"])
        L_right = float(next_arc["runoff_length"])
    else:
        s_right = total_length
        theta_right = 0.0
        L_right = RUNOFF_MIN_MM

    gap = s_right - s_left
    if gap <= 1e-9:
        return theta_left  # degenerate

    # Case 2a: extremely short straight → single smootherstep θ_left → θ_right,
    # no zero crossing even if the two thetas have the same sign.
    if gap <= MERGE_STRAIGHT_THRESHOLD_MM:
        t = (s - s_left) / gap
        return _lerp_smooth(theta_left, theta_right, t)

    # Case 2b: plenty of room — full L_runoff on each side, flat zero between.
    if L_left + L_right <= gap:
        s_left_end = s_left + L_left
        s_right_start = s_right - L_right
        if s <= s_left_end:
            t = (s - s_left) / L_left if L_left > 0 else 0.0
            return _lerp_smooth(theta_left, 0.0, t)
        if s >= s_right_start:
            t = (s - s_right_start) / L_right if L_right > 0 else 0.0
            return _lerp_smooth(0.0, theta_right, t)
        return 0.0

    # Case 2c: runoffs overlap → clip each to gap/2. Profile touches zero at
    # the midpoint (a single point, not a flat region).
    half = gap * 0.5
    mid = s_left + half
    if s <= mid:
        t = (s - s_left) / half
        return _lerp_smooth(theta_left, 0.0, t)
    t = (s - mid) / half
    return _lerp_smooth(0.0, theta_right, t)


# --- perimeter-specific convenience ----------------------------------------


def compute_banking_profile_from_curvature(
    arc_lengths_mm: np.ndarray,
    curvatures_signed: np.ndarray,
    start_height_mm: float,
    end_height_mm: float,
    max_bank_deg: float = 30.0,
    runoff_length_mm: float | None = None,
    g: float = G_MM_PER_S2,
) -> np.ndarray:
    """Build a banking profile directly from sampled signed curvature κ(s).

    Same runoff-smoothing idea as ``compute_banking_profile`` but driven by a
    continuous curvature function instead of discrete arc intervals. Used by
    the B-spline perimeter path where κ varies smoothly everywhere.

    1. Target bank at sample ``i``: ``atan(v²·|κ_i|/g)`` clamped to
       ``max_bank_deg``, signed so CCW curves (κ > 0) get a negative rodrigues
       rotation when applied to the +normal.
    2. Smooth the raw target profile with a Gaussian filter whose FWHM is
       ``runoff_length_mm`` — quintic-smootherstep runoff and a Gaussian are
       both C² everywhere, so the rails ease in/out of the bank without
       perceptible snap. Uses scipy.ndimage.gaussian_filter1d.

    Returns an ``(N, 2)`` array of ``(s_mm, bank_deg)``. N == len(arc_lengths_mm).
    """
    from scipy.ndimage import gaussian_filter1d

    s = np.asarray(arc_lengths_mm, dtype=float)
    k = np.asarray(curvatures_signed, dtype=float)
    n = len(s)
    if n == 0:
        return np.zeros((0, 2))
    total = float(s[-1]) if n > 1 else 0.0
    height_drop = start_height_mm - end_height_mm

    # 1 — raw (per-sample) target banking.
    raw = np.zeros(n)
    for i in range(n):
        frac = s[i] / total if total > 0 else 0.0
        drop = max(0.0, height_drop * (1.0 - frac))
        kappa = float(k[i])
        if abs(kappa) < 1e-12 or drop <= 0:
            continue
        v2 = 2.0 * g * drop
        bank_rad = math.atan(v2 * abs(kappa) / g)
        bank_deg = min(max_bank_deg, math.degrees(bank_rad))
        # Sign: CCW curve (κ > 0) needs negative bank to raise the +normal rail.
        raw[i] = -math.copysign(bank_deg, kappa)

    # 2 — Gaussian runoff smoothing. Sigma ≈ runoff / 4 so ~95% of the weight
    # lies within ±runoff/2 of the sample (FWHM roughly matches the window).
    L = runoff_length_mm if runoff_length_mm is not None else 200.0
    if n >= 3 and total > 0:
        avg_ds = total / (n - 1)
        sigma_samples = max(1.0, (L * 0.25) / avg_ds)
        smoothed = gaussian_filter1d(raw, sigma=sigma_samples, mode="nearest")
    else:
        smoothed = raw

    # 3 — final clamp (Gaussian can't push past the raw clamp, but be safe).
    smoothed = np.clip(smoothed, -max_bank_deg, max_bank_deg)
    return np.column_stack([s, smoothed])


def build_perimeter_banking_profile(
    primitives: list,
    lead_in_length_mm: float,
    lead_out_length_mm: float,
    start_height_mm: float,
    end_height_mm: float,
    max_bank_deg: float = 30.0,
    runoff_length_mm: float | None = None,
    table_spacing: float = PROFILE_TABLE_SPACING_MM,
) -> tuple[np.ndarray, list[dict]]:
    """Build a banking profile for a Line/Arc primitive chain plus lead-in/out.

    Returns ``(profile_table, arcs_info)`` — the 1-D lookup table and the list
    of per-arc dicts that fed it, for debug / preview use.
    """
    # First pass: arc-length ranges of each primitive (in ring-local frame).
    cum = 0.0
    ring_ranges: list[tuple[float, float, Any]] = []
    for prim in primitives:
        s_a = cum
        s_b = cum + prim.length
        ring_ranges.append((s_a, s_b, prim))
        cum = s_b
    ring_total = cum
    total_length = lead_in_length_mm + ring_total + lead_out_length_mm

    # z on the ring is linear from start_height at ring-s=0 to end_height at
    # ring-s=ring_total. Drop remaining at any ring-s is (1 − s/ring_total) × H.
    height_drop = start_height_mm - end_height_mm

    arcs_info: list[dict] = []
    for s_a_ring, s_b_ring, prim in ring_ranges:
        if prim.kind != "arc":
            continue
        s_mid_ring = 0.5 * (s_a_ring + s_b_ring)
        drop_remaining = height_drop * (1.0 - s_mid_ring / ring_total) if ring_total > 0 else 0.0
        direction_sign = +1 if prim.direction == "cw" else -1
        theta_deg = arc_target_bank_deg(
            radius_mm=prim.radius,
            drop_remaining_mm=drop_remaining,
            max_bank_deg=max_bank_deg,
            direction_sign=direction_sign,
        )
        L_run = (
            runoff_length_mm
            if runoff_length_mm is not None
            else default_runoff_length_mm(theta_deg)
        )
        arcs_info.append(
            {
                "s_a": lead_in_length_mm + s_a_ring,
                "s_b": lead_in_length_mm + s_b_ring,
                "target_bank_deg": theta_deg,
                "runoff_length": L_run,
                "radius_mm": prim.radius,
                "direction": prim.direction,
            }
        )

    profile = compute_banking_profile(arcs_info, total_length, table_spacing=table_spacing)
    return profile, arcs_info

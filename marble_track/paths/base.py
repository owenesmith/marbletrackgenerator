from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..errors import PathGenerationError

G_MM_PER_S2 = 9806.65  # gravity in mm/s^2


@dataclass(frozen=True)
class PathSample:
    x: float
    y: float
    z: float
    s: float  # arc length from start
    tangent: tuple[float, float, float]
    curvature: float  # 1/mm, planar (xy) curvature


class Path3D:
    """Ordered 3D polyline in mm, arc-length parameterized.

    +X right, +Y up in plan view, +Z up in 3D.
    """

    def __init__(
        self,
        points: Sequence[tuple[float, float, float]],
        banking_profile: np.ndarray | None = None,
    ) -> None:
        if len(points) < 2:
            raise PathGenerationError("Path needs at least 2 points")
        pts = np.asarray(points, dtype=float)
        if pts.shape[1] != 3:
            raise ValueError("points must be (N, 3)")
        self._pts = pts
        self._s = self._compute_arc_length(pts)
        if self._s[-1] <= 0:
            raise PathGenerationError("Path has zero length")
        # Optional 1-D banking lookup table: (N, 2) ndarray of (arc_length_mm, bank_deg).
        # When None, ``banking_at`` returns 0 (unbanked) — used for helper paths in tests.
        self._banking_profile = (
            np.asarray(banking_profile, dtype=float)
            if banking_profile is not None
            else None
        )

    # ---- construction helpers --------------------------------------------

    @staticmethod
    def _compute_arc_length(pts: np.ndarray) -> np.ndarray:
        diffs = np.diff(pts, axis=0)
        seglen = np.linalg.norm(diffs, axis=1)
        return np.concatenate([[0.0], np.cumsum(seglen)])

    # ---- basic accessors --------------------------------------------------

    @property
    def points(self) -> np.ndarray:
        return self._pts

    @property
    def arc_lengths(self) -> np.ndarray:
        return self._s

    def length(self) -> float:
        return float(self._s[-1])

    # ---- interpolation ----------------------------------------------------

    def _clamp_s(self, s: float) -> float:
        return max(0.0, min(self.length(), s))

    def point_at(self, s: float) -> tuple[float, float, float]:
        s = self._clamp_s(s)
        x = np.interp(s, self._s, self._pts[:, 0])
        y = np.interp(s, self._s, self._pts[:, 1])
        z = np.interp(s, self._s, self._pts[:, 2])
        return (float(x), float(y), float(z))

    def tangent_at(self, s: float) -> tuple[float, float, float]:
        """Unit tangent at arc length s (finite-difference, central)."""
        total = self.length()
        eps = max(1e-3, total * 1e-5)
        s_a = self._clamp_s(s - eps)
        s_b = self._clamp_s(s + eps)
        pa = np.array(self.point_at(s_a))
        pb = np.array(self.point_at(s_b))
        d = pb - pa
        n = np.linalg.norm(d)
        if n == 0:
            return (1.0, 0.0, 0.0)
        d = d / n
        return (float(d[0]), float(d[1]), float(d[2]))

    def curvature_at(self, s: float) -> float:
        """Planar (xy) curvature magnitude at arc length s, 1/mm, always >= 0."""
        return abs(self._signed_curvature_at(s))

    def _signed_curvature_at(self, s: float) -> float:
        """Planar (xy) curvature at arc length s with sign:
        positive = counter-clockwise turn, negative = clockwise.

        eps is the arc-length window for the 3-point discrete estimate; it must
        exceed the typical point spacing of the stored polyline, otherwise all
        three samples interpolate to nearly the same point and the result
        collapses to zero.
        """
        total = self.length()
        eps = max(2.0, total * 0.005)
        s0 = self._clamp_s(s - eps)
        s2 = self._clamp_s(s + eps)
        s1 = 0.5 * (s0 + s2)
        p0 = np.array(self.point_at(s0))
        p1 = np.array(self.point_at(s1))
        p2 = np.array(self.point_at(s2))
        a = p1[:2] - p0[:2]
        b = p2[:2] - p1[:2]
        la = np.linalg.norm(a)
        lb = np.linalg.norm(b)
        if la == 0 or lb == 0:
            return 0.0
        cross_z = a[0] * b[1] - a[1] * b[0]  # + = CCW
        dot = a[0] * b[0] + a[1] * b[1]
        angle = math.atan2(abs(cross_z), dot)
        arc = 0.5 * (la + lb)
        if arc == 0:
            return 0.0
        return math.copysign(angle / arc, cross_z)

    # ---- resampling -------------------------------------------------------

    def resample(self, spacing_mm: float) -> "Path3D":
        if spacing_mm <= 0:
            raise ValueError("spacing must be > 0")
        total = self.length()
        n = max(2, int(math.ceil(total / spacing_mm)) + 1)
        s_new = np.linspace(0.0, total, n)
        new_pts = np.stack(
            [
                np.interp(s_new, self._s, self._pts[:, 0]),
                np.interp(s_new, self._s, self._pts[:, 1]),
                np.interp(s_new, self._s, self._pts[:, 2]),
            ],
            axis=1,
        )
        return Path3D([tuple(p) for p in new_pts])

    # ---- banking ---------------------------------------------------------

    # --- banking profile (lookup-table based) ------------------------------

    @property
    def banking_profile(self) -> np.ndarray | None:
        """The attached banking lookup table, or None if this path is unbanked."""
        return self._banking_profile

    def set_banking_profile(self, profile: np.ndarray | None) -> None:
        """Attach or replace the banking profile. Call at path construction time."""
        self._banking_profile = (
            np.asarray(profile, dtype=float) if profile is not None else None
        )

    def banking_at(
        self,
        s: float,
        max_bank_deg: float = 30.0,
        smoothing_window_mm: float | None = None,
    ) -> float:
        """Look up the banking angle (degrees) at arc length ``s`` from the
        precomputed profile table attached to this path.

        The ``max_bank_deg`` and ``smoothing_window_mm`` arguments are accepted
        for API compatibility with older callers (segments.py passes them) and
        IGNORED — both clamping and smoothing happen during profile construction.

        If no profile has been attached (e.g. a test-harness Path3D), returns
        ``0.0`` unconditionally — the path is treated as unbanked.
        """
        _ = max_bank_deg, smoothing_window_mm
        if self._banking_profile is None or self._banking_profile.size == 0:
            return 0.0
        s = self._clamp_s(s)
        s_arr = self._banking_profile[:, 0]
        bank_arr = self._banking_profile[:, 1]
        return float(np.interp(s, s_arr, bank_arr))

    # ---- utilities -------------------------------------------------------

    def samples(self, n: int) -> list[PathSample]:
        s_vals = np.linspace(0.0, self.length(), n)
        out = []
        for s in s_vals:
            x, y, z = self.point_at(float(s))
            out.append(
                PathSample(
                    x=x,
                    y=y,
                    z=z,
                    s=float(s),
                    tangent=self.tangent_at(float(s)),
                    curvature=self.curvature_at(float(s)),
                )
            )
        return out

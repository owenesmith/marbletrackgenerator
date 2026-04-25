from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from .errors import FootprintTooLargeError

MAX_DIMENSION_MM = 28.0 * 25.4  # 28 inches -> 711.2 mm


@dataclass(frozen=True)
class Bounds:
    minx: float
    miny: float
    maxx: float
    maxy: float

    @property
    def width(self) -> float:
        return self.maxx - self.minx

    @property
    def height(self) -> float:
        return self.maxy - self.miny


class Footprint:
    """2D footprint polygon in millimeters. The polygon itself defines the
    walkable area — a U-shape is a concave polygon, not a polygon with a hole.

    +X right, +Y up in plan view. Sits on the z=0 plane.
    """

    def __init__(self, vertices: Sequence[tuple[float, float]]) -> None:
        if len(vertices) < 3:
            raise ValueError("Footprint needs at least 3 vertices")
        self._polygon = Polygon(vertices)
        if not self._polygon.is_valid:
            raise ValueError(f"Footprint polygon is invalid: {self._polygon}")

        b = self.bounds()
        if b.width > MAX_DIMENSION_MM or b.height > MAX_DIMENSION_MM:
            raise FootprintTooLargeError(
                f"Footprint bounding box {b.width:.1f}x{b.height:.1f}mm exceeds "
                f"CNC limit of {MAX_DIMENSION_MM:.1f}mm (28\")."
            )

    # ---- properties -------------------------------------------------------

    @property
    def polygon(self) -> Polygon:
        return self._polygon

    # ---- queries ----------------------------------------------------------

    def contains(self, x: float, y: float) -> bool:
        """Returns True if (x, y) is inside the polygon OR on its boundary."""
        p = Point(x, y)
        return self._polygon.covers(p)

    def bounds(self) -> Bounds:
        minx, miny, maxx, maxy = self._polygon.bounds
        return Bounds(minx, miny, maxx, maxy)

    def inset(self, margin_mm: float) -> BaseGeometry:
        """Return the polygon shrunk inward by ``margin_mm``."""
        if margin_mm < 0:
            raise ValueError("inset margin must be >= 0")
        return self._polygon.buffer(-margin_mm)

    def area(self) -> float:
        return self._polygon.area

    def centroid(self) -> tuple[float, float]:
        """For a concave polygon the true centroid may fall outside the polygon
        itself. In that case we fall back to ``representative_point``, which is
        guaranteed inside.
        """
        c = self._polygon.centroid
        if self._polygon.contains(c):
            return (c.x, c.y)
        rp = self._polygon.representative_point()
        return (rp.x, rp.y)


def from_inches(vertices_in: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(x * 25.4, y * 25.4) for (x, y) in vertices_in]

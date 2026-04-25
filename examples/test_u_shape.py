"""Hardcoded octagonal U-shape demo.

Running this file is equivalent to ``python -m marble_track.cli --demo``.
"""
from __future__ import annotations

import sys

from marble_track.cli import main
from marble_track.demo_shapes import build_octagonal_u_footprint

FOOTPRINT_VERTICES, PLANK_WIDTHS = build_octagonal_u_footprint(
    plank_width=100.0, bottom_half_width=100.0, arm_height=300.0,
)
BALL_DIAMETER_MM = 44.0
START_HEIGHT_MM = 300.0
END_HEIGHT_MM = 20.0
MIN_WALL_CLEARANCE_MM = 6.35
LAP_COUNT = 1


if __name__ == "__main__":
    print(f"[demo] Loaded octagonal U, plank widths: "
          f"{[round(w, 2) for w in PLANK_WIDTHS]}")
    sys.exit(main(["--demo"]))

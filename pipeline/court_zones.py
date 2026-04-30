"""Court-zone overlay drawing, decoupled from the event classifier.

Detect computes the zone polygons once (via PadelEventClassifier.set_court_geometry)
and serializes them into the bundle; render reads them back and draws with
`draw_court_zones`.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

_WALL_COLOR = (0, 0, 200)     # red
_FLOOR_COLOR = (0, 140, 255)  # orange


def zones_from_classifier(classifier: Any) -> dict[str, Any]:
    """Snapshot the classifier's computed geometry for serialization."""
    return {
        "court_polygon": classifier.court_polygon,
        "wall_zones": classifier.wall_zones,
        "court_center": classifier.court_center,
        "wall_prox": classifier.wall_prox_m * classifier.pixels_per_meter,
    }


def _line_band_polygon(p1, p2, half_width: float) -> np.ndarray | None:
    a = np.asarray(p1, dtype=float)
    b = np.asarray(p2, dtype=float)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-8:
        return None
    perp = np.array([-d[1], d[0]]) / length * half_width
    return np.array(
        [a + perp, a - perp, b - perp, b + perp], dtype=np.int32
    ).reshape((-1, 1, 2))


def draw_court_zones(frame, zones: dict[str, Any], alpha: float = 0.25):
    wall_zones = zones.get("wall_zones") or []
    if not wall_zones:
        return frame

    court_polygon = zones.get("court_polygon")
    court_center = zones.get("court_center")
    wall_prox = zones["wall_prox"]

    overlay = frame.copy()

    if court_polygon is not None:
        cv2.fillPoly(overlay, [court_polygon], _FLOOR_COLOR)

    for wall in wall_zones:
        quad = _line_band_polygon(wall["p1"], wall["p2"], wall_prox)
        if quad is not None:
            cv2.fillPoly(overlay, [quad], _WALL_COLOR)

    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    for wall in wall_zones:
        p1 = tuple(map(int, wall["p1"]))
        p2 = tuple(map(int, wall["p2"]))
        cv2.line(frame, p1, p2, _WALL_COLOR, 2)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(frame, wall["name"], (mid[0] + 4, mid[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WALL_COLOR, 1)

    if court_polygon is not None:
        cv2.polylines(frame, [court_polygon], True, _FLOOR_COLOR, 1)
        if court_center is not None:
            cx, cy = map(int, court_center)
            cv2.putText(frame, "floor zone", (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, _FLOOR_COLOR, 1)

    return frame

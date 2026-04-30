import logging

import cv2
import pandas as pd
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class BallTracker:
    # Maximum pixels the ball can travel between consecutive frames before
    # we consider the detection a likely identity switch.
    MAX_JUMP_PX = 150
    # When a candidate is farther than MAX_JUMP_PX from the prediction,
    # it must exceed this confidence to override the tracker.
    HIGH_CONF_OVERRIDE = 0.45
    # Number of consecutive "lost" frames before the tracker resets and
    # accepts any detection again.
    MAX_LOST_FRAMES = 8
    # How many past positions to keep for velocity estimation.
    _VEL_HISTORY = 4

    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self._history = []
        self._velocity = (0.0, 0.0)
        self._lost_count = 0

    def _bbox_center(self, bbox):
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    def _estimate_velocity(self, history):
        if len(history) < 2:
            return (0.0, 0.0)
        pts = history[-self._VEL_HISTORY:]
        n = len(pts)
        if n < 2:
            return (0.0, 0.0)
        dx = sum(pts[i + 1][0] - pts[i][0] for i in range(n - 1)) / (n - 1)
        dy = sum(pts[i + 1][1] - pts[i][1] for i in range(n - 1)) / (n - 1)
        return (dx, dy)

    def _predict_position(self, last_pos, velocity, n_lost):
        steps = n_lost + 1
        return (last_pos[0] + velocity[0] * steps,
                last_pos[1] + velocity[1] * steps)

    def detect_frame(self, frame) -> dict:
        """Run detection + tracking on a single frame. Uses and mutates
        instance state (history, velocity, lost_count)."""
        results = self.model.predict(frame, conf=0.15)[0]

        candidates = []
        for box in results.boxes:
            bbox = box.xyxy.tolist()[0]
            conf = float(box.conf[0])
            center = self._bbox_center(bbox)
            candidates.append((bbox, conf, center))

        ball_dict: dict = {}

        if not candidates:
            self._lost_count += 1
            return ball_dict

        if not self._history or self._lost_count >= self.MAX_LOST_FRAMES:
            best = max(candidates, key=lambda c: c[1])
            ball_dict[1] = best[0]
            self._history.append(best[2])
            self._velocity = self._estimate_velocity(self._history)
            self._lost_count = 0
            return ball_dict

        predicted = self._predict_position(
            self._history[-1], self._velocity, self._lost_count
        )

        scored = []
        for bbox, conf, center in candidates:
            dist = ((center[0] - predicted[0]) ** 2
                    + (center[1] - predicted[1]) ** 2) ** 0.5
            scored.append((dist, conf, bbox, center))
        scored.sort(key=lambda s: s[0])
        best_dist, best_conf, best_bbox, best_center = scored[0]

        if best_dist <= self.MAX_JUMP_PX:
            ball_dict[1] = best_bbox
            self._history.append(best_center)
            self._velocity = self._estimate_velocity(self._history)
            self._lost_count = 0
        elif best_conf >= self.HIGH_CONF_OVERRIDE:
            # Far from prediction but very confident — accept and re-init
            ball_dict[1] = best_bbox
            self._history = [best_center]
            self._velocity = (0.0, 0.0)
            self._lost_count = 0
        else:
            # Far from prediction AND low confidence — likely a false positive
            self._lost_count += 1

        if len(self._history) > self._VEL_HISTORY * 2:
            self._history = self._history[-self._VEL_HISTORY * 2:]

        return ball_dict

    def interpolate_detections(self, ball_detections):
        nan_row = (float("nan"),) * 4
        rows = []
        for frame_idx, frame in enumerate(ball_detections):
            bbox = frame.get(1)
            if bbox is None:
                rows.append(nan_row)
                continue
            if len(bbox) != 4:
                logger.warning(
                    "dropping malformed ball bbox at frame %d (len=%d)",
                    frame_idx, len(bbox),
                )
                rows.append(nan_row)
                continue
            rows.append(tuple(float(v) for v in bbox))

        df = pd.DataFrame(rows, columns=["x1", "y1", "x2", "y2"])
        df = df.interpolate().bfill().ffill()

        return [{1: row} for row in df.to_numpy().tolist()]

    @staticmethod
    def draw_bbox(frame, bbox):
        """Draw a single ball bbox on one frame. `bbox` may be None."""
        if bbox is None:
            return frame
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "Ball ID: 1", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame

import logging
from collections import Counter
from enum import Enum

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from constants import LINE_WIDTH
from trackers.pose_player_tracker import KP_LEFT_WRIST, KP_RIGHT_WRIST

logger = logging.getLogger(__name__)


class BallEvent(Enum):
    SHOT         = "shot"
    WALL_BOUNCE  = "wall"
    FLOOR_BOUNCE = "floor"
    UNKNOWN      = "unknown"


class PadelEventClassifier:
    """
    Multi-signal event classifier that distinguishes player shots from
    wall/floor bounces by combining four independent signals:

      Signal 1 – Kinematic analysis
        Velocity vectors before and after each trajectory change point are
        compared for speed ratio and direction change.  A reflection check
        tests whether the outgoing angle matches the law of reflection for
        the nearest court wall.

      Signal 2 – Player proximity (bounding box)
        The Euclidean distance from the event position to the nearest point
        on each player's bounding box is computed.  Being within
        player_proximity_thresh pixels gates the "player nearby" branches
        of the decision tree.

      Signal 3 – Spatial court context
        Court wall positions (derived from the court keypoints homography)
        are used to flag events near a wall or inside the court polygon.
        Events in wall proximity that also satisfy the reflection geometry
        are classified as wall bounces; events near the floor with the
        vertical velocity component reversed are classified as floor bounces.

      Signal 4 – Wrist swing detection
        When pose data is available, per-player wrist acceleration (peak −
        median wrist speed across a window around the event) and wrist-to-
        ball distance are combined to detect the swing signature of a hit.
        Used both to override other signals at high confidence and to
        attribute shots to a specific player (hitter_id).

    The four signals are fused in a priority-ordered decision tree.
    """

    # Reference FPS that all frame-count defaults are calibrated for.
    _BASE_FPS = 25.0

    def __init__(
        self,
        fps:                     float = _BASE_FPS,
        player_proximity_m:      float = 1.2,
        wall_proximity_m:        float = 0.4,
        speed_ratio_thresh:      float = 0.85,
        angle_reflection_thresh: float = 25.0,
        velocity_window_sec:     float = 0.2,
        swing_accel_thresh:      float = 15.0,
        wrist_prox_m:            float = 1.2,
        prox_scale:              float = 50.0,
        wrist_prox_fallback_mult: float = 1.5,
    ):
        """
        Parameters
        ----------
        fps : float
            Frame rate of the input video.
        player_proximity_m : meters
            Maximum foot-to-event distance that counts as "player nearby".
        wall_proximity_m : meters
            Maximum distance from a wall line that counts as "near wall".
        speed_ratio_thresh : float
            Speed ratio (v_after / v_before) below which a bounce is more
            likely than a shot.
        angle_reflection_thresh : degrees
            Maximum deviation between the actual outgoing direction and the
            theoretical reflected direction for it to count as a reflection.
        velocity_window_sec : seconds
            Time window used to estimate the velocity vector on each
            side of a change point.
        swing_accel_thresh : pixels/frame
            Minimum wrist-speed acceleration (peak − median within the
            swing window) required to count as a swing. Resolution- and
            fps-dependent; calibrated for ~25 fps HD footage.
        wrist_prox_m : meters
            Maximum wrist-to-ball distance at the event frame for a swing
            to be accepted.
        prox_scale : pixels
            Scaling factor used when combining acceleration and proximity
            into a single candidate score: score = accel − prox / prox_scale.
            Larger values weight acceleration more heavily. Resolution-
            dependent — stays in pixels for now.
        wrist_prox_fallback_mult : float
            When the swing signature is too weak to cleanly trigger, a
            candidate whose wrist is within
            wrist_prox_m * wrist_prox_fallback_mult of the ball is still
            returned as a low-confidence hitter so SHOT events can be
            attributed.
        """
        self.fps                = fps
        self.player_prox_m      = player_proximity_m
        self.wall_prox_m        = wall_proximity_m
        self.speed_ratio_t      = speed_ratio_thresh
        self.angle_thresh       = angle_reflection_thresh
        self.vel_window         = max(1, round(velocity_window_sec * fps))
        self.swing_accel_thresh       = swing_accel_thresh
        self.wrist_prox_m             = wrist_prox_m
        self.prox_scale               = prox_scale
        self.wrist_prox_fallback_mult = wrist_prox_fallback_mult
        self.wall_zones:    list            = []
        self.court_polygon: np.ndarray | None = None
        self.court_center:  np.ndarray      = np.array([0.0, 0.0])
        # Set by set_court_geometry() from the court keypoints. Fallback
        # matches ~1080p padel footage so classification still runs if
        # geometry setup was skipped.
        self.pixels_per_meter: float = 100.0


    def set_court_geometry(self, court_keypoints: list):
        """
        Derive wall lines from detected court keypoints, accounting for the
        camera's perspective angle.

        Parameters
        ----------
        court_keypoints : list of (id, x, y)
        """
        if len(court_keypoints) < 4:
            return

        pts = np.array([(x, y) for _, x, y in court_keypoints], dtype=float)

        s = pts.sum(axis=1)    # x + y
        d = pts[:, 0] - pts[:, 1]  # x - y

        tl = pts[np.argmin(s)]   # top-left  (far-left)
        br = pts[np.argmax(s)]   # bottom-right (near-right)
        tr = pts[np.argmax(d)]   # top-right (far-right)
        bl = pts[np.argmin(d)]   # bottom-left (near-left)

        self.court_center = pts.mean(axis=0)

        self.court_polygon = np.array(
            [tl, tr, br, bl], dtype=np.int32
        ).reshape((-1, 1, 2))

        # Named wall lines: each is a pair of corner points
        self.wall_zones = [
            {"name": "left",  "p1": tl, "p2": bl},
            {"name": "right", "p1": tr, "p2": br},
            {"name": "far",   "p1": tl, "p2": tr},
            {"name": "near",  "p1": bl, "p2": br},
        ]

        # Average the near and far baselines — both are LINE_WIDTH meters
        # wide in reality. Averaging smooths out perspective so a single
        # pixels/meter ratio works reasonably across the whole court.
        near_baseline_px = float(np.linalg.norm(br - bl))
        far_baseline_px  = float(np.linalg.norm(tr - tl))
        self.pixels_per_meter = (near_baseline_px + far_baseline_px) / 2.0 / LINE_WIDTH

    def _point_to_segment_dist(
        self,
        point: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
    ) -> float:
        """Shortest (perpendicular) distance from *point* to segment p1-p2 (wall)."""
        p  = np.asarray(point, dtype=float)
        a  = np.asarray(p1,    dtype=float)
        b  = np.asarray(p2,    dtype=float)
        ab = b - a
        ab_len_sq = float(np.dot(ab, ab))
        if ab_len_sq < 1e-12:
            return float(np.linalg.norm(p - a))
        t = float(np.dot(p - a, ab) / ab_len_sq)
        t = max(0.0, min(1.0, t))
        proj = a + t * ab
        return float(np.linalg.norm(p - proj))

    def _wall_inward_normal(self, wall: dict) -> np.ndarray | None:
        """
        Unit normal of a wall line that points toward the court interior.
        The wall is defined by wall['p1'] and wall['p2'].
        """
        if not self.wall_zones:
            return None
        d = np.asarray(wall["p2"], dtype=float) - np.asarray(wall["p1"], dtype=float)
        length = np.linalg.norm(d)
        if length < 1e-8:
            return None
        perp = np.array([-d[1], d[0]]) / length
        # Flip if pointing away from court center
        mid      = (np.asarray(wall["p1"], dtype=float) + np.asarray(wall["p2"], dtype=float)) / 2
        to_center = self.court_center - mid
        if np.dot(perp, to_center) < 0:
            perp = -perp
        return perp

    def classify_events(
        self, ball_detections: list, player_detections: list,
        pose_detections: list | None = None,
    ) -> list[tuple]:
        """
        Detect all trajectory change points and return a classification for
        each one.

        Parameters
        ----------
        ball_detections : list of dicts
        player_detections : list of dicts  {track_id: bbox}
        pose_detections : list of dicts  {track_id: (17,3) array}, optional
            If provided, wrist velocity is used as Signal 4 (swing detection).

        Returns
        -------
        list of (frame_idx, BallEvent, confidence, hitter_id)
            hitter_id is the track ID of the player whose swing was detected,
            or None if no swing was used for this event.
        """
        change_points, centers = self._detect_change_points(ball_detections)

        wrist_data = {}
        if pose_detections:
            wrist_data = self._compute_wrist_data(pose_detections)

        results = []

        for frame_idx in change_points:
            pos = centers[frame_idx]
            if np.any(np.isnan(pos)):
                results.append((frame_idx, BallEvent.UNKNOWN, 0.30, None))
                continue

            v_before, v_after = self._estimate_velocity(centers, frame_idx)

            #Signal 1: kinematics
            v_before_valid = not np.any(np.isnan(v_before))
            v_after_valid = not np.any(np.isnan(v_after))
            v_before_mag = np.linalg.norm(v_before) if v_before_valid else 0.0
            v_after_mag = np.linalg.norm(v_after) if v_after_valid else 0.0
            if v_before_valid and v_after_valid and v_before_mag > 1e-6:
                speed_ratio = v_after_mag / v_before_mag
            else:
                speed_ratio = None
            angle_change  = self._angle_between(v_before, v_after)
            is_reflection = self._check_reflection(v_before, v_after, pos)

            #Signal 2: player proximity
            player_frame  = (
                player_detections[frame_idx]
                if frame_idx < len(player_detections) else {}
            )
            min_player_dist = self._min_player_dist(pos, player_frame)
            player_nearby = min_player_dist < self.player_prox_m * self.pixels_per_meter

            #Signal 3: spatial context
            near_wall  = self._is_near_wall(pos)
            near_floor = self._is_near_floor(pos)

            #Signal 4: wrist swing detection
            swing_detected = False
            swing_confidence = 0.0
            swing_hitter_id = None
            if wrist_data:
                swing_detected, swing_hitter_id, swing_confidence = self._detect_swing(
                    wrist_data, frame_idx, player_frame, pos,
                )

            event_type, confidence = self._decision_tree(
                player_nearby, near_wall, near_floor,
                is_reflection, speed_ratio, angle_change,
                v_before, v_after,
                swing_detected, swing_confidence,
            )
            # Attribute any SHOT to the best hitter candidate we found,
            # even when the swing threshold wasn't cleanly met.
            hitter_id = swing_hitter_id if event_type == BallEvent.SHOT else None
            results.append((frame_idx, event_type, confidence, hitter_id))

            if logger.isEnabledFor(logging.DEBUG):
                swing_str = f"  swing={swing_detected}({swing_confidence:.2f})" if wrist_data else ""
                speed_ratio_str = "None" if speed_ratio is None else f"{speed_ratio:.2f}"
                logger.debug(
                    "frame=%4d  type=%-6s  conf=%.2f  pos=(%.0f,%.0f)  "
                    "player_dist=%.0fpx  player_nearby=%s  near_wall=%s  near_floor=%s  "
                    "speed_ratio=%s  angle=%s  reflection=%s%s",
                    frame_idx, event_type.value, confidence, pos[0], pos[1],
                    min_player_dist, player_nearby, near_wall, near_floor,
                    speed_ratio_str, angle_change, is_reflection, swing_str,
                )

        counts = Counter(evt for _, evt, _, _ in results)
        logger.info(
            "%d events detected: %s",
            len(results),
            {evt.value: counts.get(evt, 0) for evt in BallEvent},
        )

        return results

    def get_shots(
        self, ball_detections: list, player_detections: list,
        pose_detections: list | None = None,
    ) -> list[tuple]:
        """Return (frame_idx, confidence, hitter_id) tuples for SHOT events."""
        return [
            (f, conf, hid)
            for f, evt, conf, hid in self.classify_events(
                ball_detections, player_detections, pose_detections
            )
            if evt == BallEvent.SHOT
        ]

    def _detect_change_points(
        self, ball_detections: list
    ) -> tuple[list[int], np.ndarray]:
        """
        Return (change_point_frame_indices, centers_array).

        Detects trajectory change points using three complementary signals:
          1. Vertical (y) peaks/troughs
          2. Horizontal (x) peaks/troughs
          3. Angular change — catches direction reversals that don't show
             as clear peaks on either axis alone (e.g. diagonal shots)
        """
        centers = self._get_ball_centers(ball_detections)
        df = pd.DataFrame(centers, columns=["cx", "cy"])

        # Scale all frame-count parameters by FPS ratio
        _s = self.fps / self._BASE_FPS
        roll_window = max(1, round(5 * _s))
        peak_dist   = max(1, round(15 * _s))

        #Signal 1: y-axis peaks/troughs
        df["mid_y_roll"] = (
            df["cy"].rolling(window=roll_window, min_periods=1, center=False).mean()
        )
        y_values = df["mid_y_roll"].fillna(0).values

        y_peaks,   _ = find_peaks( y_values, distance=peak_dist, prominence=10)
        y_troughs, _ = find_peaks(-y_values, distance=peak_dist, prominence=10)

        #Signal 2: x-axis peaks/troughs
        df["mid_x_roll"] = (
            df["cx"].rolling(window=roll_window, min_periods=1, center=False).mean()
        )
        x_values = df["mid_x_roll"].fillna(0).values

        x_peaks,   _ = find_peaks( x_values, distance=peak_dist, prominence=15)
        x_troughs, _ = find_peaks(-x_values, distance=peak_dist, prominence=15)

        #Signal 3: angular change between velocity vectors
        angle_window = max(2, round(3 * _s))
        angle_change_points = self._detect_angular_change_points(
            centers, angle_window, peak_dist,
            angle_thresh_deg=60.0,
        )

        # Merge all change points and deduplicate
        all_candidates = sorted(set(
            list(y_peaks) + list(y_troughs) +
            list(x_peaks) + list(x_troughs) +
            list(angle_change_points)
        ))

        # Keep the earliest in each cluster of peak_dist frames
        change_points = []
        for cp in all_candidates:
            if not change_points or cp - change_points[-1] >= peak_dist:
                change_points.append(cp)

        return change_points, centers

    def _detect_angular_change_points(
        self,
        centers: np.ndarray,
        window: int,
        min_distance: int,
        angle_thresh_deg: float = 60.0,
    ) -> list[int]:
        """
        Find frames where the ball's direction of travel changes sharply.

        For each frame, computes velocity vectors before and after,
        measures the angle between them, and returns
        frames where that angle exceeds *angle_thresh_deg*.
        """
        n = len(centers)
        angles = np.full(n, 0.0)

        for i in range(window, n - window):
            p_before = centers[i - window]
            p_current = centers[i]
            p_after = centers[i + window]

            if np.any(np.isnan(p_before)) or np.any(np.isnan(p_current)) or np.any(np.isnan(p_after)):
                continue

            v_in = p_current - p_before
            v_out = p_after - p_current

            mag_in = np.linalg.norm(v_in)
            mag_out = np.linalg.norm(v_out)
            if mag_in < 1e-6 or mag_out < 1e-6:
                continue

            cos_a = np.clip(np.dot(v_in, v_out) / (mag_in * mag_out), -1.0, 1.0)
            angles[i] = np.degrees(np.arccos(cos_a))

        peaks, _ = find_peaks(angles, distance=min_distance, height=angle_thresh_deg)
        return list(peaks)

    def _get_ball_centers(self, ball_detections: list) -> np.ndarray:
        centers = []
        for det in ball_detections:
            bbox = det.get(1)
            if bbox and len(bbox) == 4:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                centers.append((cx, cy))
            else:
                centers.append((np.nan, np.nan))
        return np.array(centers, dtype=float)

    def _estimate_velocity(
        self, centers: np.ndarray, frame_idx: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Estimate velocity vectors immediately before and after frame_idx.
        Searches within vel_window frames on each side.
        """
        n = len(centers)
        nan_vec = np.array([np.nan, np.nan])

        v_before = nan_vec.copy()
        for lag in range(1, self.vel_window + 1):
            i = frame_idx - lag
            if i >= 0 and not np.any(np.isnan(centers[i])):
                v_before = centers[frame_idx] - centers[i]
                break

        v_after = nan_vec.copy()
        for lag in range(1, self.vel_window + 1):
            j = frame_idx + lag
            if j < n and not np.any(np.isnan(centers[j])):
                v_after = centers[j] - centers[frame_idx]
                break

        return v_before, v_after

    def _angle_between(self, v1: np.ndarray, v2: np.ndarray) -> float | None:
        """Angle in degrees between two vectors, or None if either is NaN/zero."""
        if np.any(np.isnan(v1)) or np.any(np.isnan(v2)):
            return None
        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
        if denom < 1e-8:
            return None
        cos_a = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos_a)))

    def _check_reflection(
        self, v_in: np.ndarray, v_out: np.ndarray, position: np.ndarray
    ) -> bool:
        """
        Return True if the direction change at a position is consistent with
        the law of reflection for the nearest court wall.
        """
        if np.any(np.isnan(v_in)) or np.any(np.isnan(v_out)):
            return False
        wall_normal = self._get_nearest_wall_normal(position)
        if wall_normal is None:
            return False
        v_reflected = v_in - 2.0 * np.dot(v_in, wall_normal) * wall_normal
        deviation = self._angle_between(v_out, v_reflected)
        return deviation is not None and deviation < self.angle_thresh

    def _get_nearest_wall_normal(
        self, position: np.ndarray
    ) -> np.ndarray | None:
        """Return the inward-pointing normal of the closest wall line."""
        if not self.wall_zones:
            return None
        best_dist   = float("inf")
        best_normal = None
        for wall in self.wall_zones:
            dist = self._point_to_segment_dist(position, wall["p1"], wall["p2"])
            if dist < best_dist:
                best_dist   = dist
                best_normal = self._wall_inward_normal(wall)
        return best_normal

    def _is_near_wall(self, position: np.ndarray) -> bool:
        """True if position is within wall_prox_m of any wall line."""
        wall_prox_px = self.wall_prox_m * self.pixels_per_meter
        for wall in self.wall_zones:
            if self._point_to_segment_dist(position, wall["p1"], wall["p2"]) < wall_prox_px:
                return True
        return False

    def _is_near_floor(self, position: np.ndarray) -> bool:
        """
        True if *position* is inside the court polygon.
        Floor bounces can only occur within the playing area.
        """
        if self.court_polygon is None:
            return False
        pt = (float(position[0]), float(position[1]))
        return cv2.pointPolygonTest(self.court_polygon, pt, False) >= 0

    def _vertical_bounce_check(
        self, v_before: np.ndarray, v_after: np.ndarray
    ) -> bool:
        """
        Floor bounce signature: vertical velocity component reverses sign
        while the horizontal component stays mostly the same.
        """
        if np.any(np.isnan(v_before)) or np.any(np.isnan(v_after)):
            return False
        vy_reversed        = v_before[1] * v_after[1] < 0
        horizontal_similar = (
            abs(v_after[0]) / max(abs(v_before[0]), 1e-6) > 0.7
        )
        return vy_reversed and horizontal_similar

    def _min_player_dist(
        self, event_pos: np.ndarray, player_frame: dict
    ) -> float:
        if not player_frame:
            return float("inf")
        dists = []
        for bbox in player_frame.values():
            x1, y1, x2, y2 = bbox
            # Nearest point on the bounding box to the ball position
            closest_x = max(x1, min(event_pos[0], x2))
            closest_y = max(y1, min(event_pos[1], y2))
            closest = np.array([closest_x, closest_y])
            dists.append(float(np.linalg.norm(event_pos - closest)))
        return min(dists)

    def _compute_wrist_data(self, pose_detections: list) -> dict:
        """
        Compute per-player wrist positions and velocity magnitudes across all
        frames. Positions are used for ball-proximity scoring at event time;
        velocities are used to detect the wrist-acceleration signature of a
        swing.

        Returns
        -------
        {track_id: {'vel': (n_frames,), 'lw': (n_frames, 2), 'rw': (n_frames, 2)}}
        """
        n_frames = len(pose_detections)

        all_ids = set()
        for frame_poses in pose_detections:
            all_ids.update(frame_poses.keys())

        data = {}
        for tid in all_ids:
            lw_positions = np.full((n_frames, 2), np.nan)
            rw_positions = np.full((n_frames, 2), np.nan)
            for f in range(n_frames):
                kps = pose_detections[f].get(tid)
                if kps is None:
                    continue
                lw = kps[KP_LEFT_WRIST]
                rw = kps[KP_RIGHT_WRIST]
                if lw[2] > 0.3:
                    lw_positions[f] = [lw[0], lw[1]]
                if rw[2] > 0.3:
                    rw_positions[f] = [rw[0], rw[1]]

            vel = np.full(n_frames, np.nan)
            for f in range(1, n_frames):
                vel_l = np.nan
                vel_r = np.nan
                if (not np.any(np.isnan(lw_positions[f])) and
                        not np.any(np.isnan(lw_positions[f - 1]))):
                    vel_l = np.linalg.norm(lw_positions[f] - lw_positions[f - 1])
                if (not np.any(np.isnan(rw_positions[f])) and
                        not np.any(np.isnan(rw_positions[f - 1]))):
                    vel_r = np.linalg.norm(rw_positions[f] - rw_positions[f - 1])
                if not (np.isnan(vel_l) and np.isnan(vel_r)):
                    vel[f] = np.nanmax([vel_l, vel_r])

            data[tid] = {'vel': vel, 'lw': lw_positions, 'rw': rw_positions}

        return data

    def _detect_swing(
        self,
        wrist_data: dict,
        frame_idx: int,
        player_frame: dict,
        event_pos: np.ndarray,
        lookback: int = 5,
    ) -> tuple[bool, int | None, float]:
        """
        Identify the hitter by combining two per-player signals at the ball's
        direction-change frame:

          - wrist acceleration: peak - median wrist speed over
            [frame_idx - lookback, frame_idx + 3]  (swing signature)
          - wrist proximity:    min(left, right) wrist-to-ball distance at
                                frame_idx  (you can't hit what you can't reach)

        Candidates are ranked by  score = accel - prox / self.prox_scale.
        The top candidate is returned as the hitter; swing_detected is True
        only when both signals individually clear their thresholds.

        Returns
        -------
        (swing_detected, hitter_track_id, swing_confidence)
        """
        candidates = []  # (score, tid, accel, prox)

        for tid in player_frame.keys():
            entry = wrist_data.get(tid)
            if entry is None:
                continue
            vel = entry['vel']
            lw  = entry['lw']
            rw  = entry['rw']

            #wrist acceleration over window
            start = max(0, frame_idx - lookback)
            end   = min(len(vel), frame_idx + 3)
            window = vel[start:end]
            valid  = window[~np.isnan(window)]
            if len(valid) < 3:
                continue
            accel = float(np.max(valid) - np.median(valid))

            #wrist-to-ball proximity at frame_idx
            if frame_idx >= len(lw):
                continue
            prox = float('inf')
            for w_pos in (lw[frame_idx], rw[frame_idx]):
                if not np.any(np.isnan(w_pos)):
                    d = float(np.linalg.norm(w_pos - event_pos))
                    if d < prox:
                        prox = d
            if not np.isfinite(prox):
                continue

            score = accel - prox / self.prox_scale
            candidates.append((score, tid, accel, prox))

        if not candidates:
            return False, None, 0.0

        candidates.sort(key=lambda c: c[0], reverse=True)
        _, best_tid, best_accel, best_prox = candidates[0]

        wrist_prox_px = self.wrist_prox_m * self.pixels_per_meter
        swing_detected = (
            best_accel > self.swing_accel_thresh
            and best_prox < wrist_prox_px
        )

        if swing_detected:
            # accel_conf saturates at 4× threshold: confidence scales with how
            # far above the trigger the wrist acceleration got.
            accel_conf = min(
                1.0,
                (best_accel - self.swing_accel_thresh) / (self.swing_accel_thresh * 3),
            )
            prox_conf  = max(0.0, 1.0 - best_prox / wrist_prox_px)
            conf = min(0.95, 0.5 + 0.25 * accel_conf + 0.25 * prox_conf)
            return True, best_tid, conf

        # No confident swing — but if a wrist is plausibly within reach, still
        # return the best candidate so SHOT events can be attributed to it.
        # Confidence stays below the 0.7 "P0 override" threshold in the
        # decision tree so event classification isn't affected.
        if best_prox < wrist_prox_px * self.wrist_prox_fallback_mult:
            return False, best_tid, 0.3

        return False, None, 0.0

    def _decision_tree(
        self,
        player_nearby:    bool,
        near_wall:        bool,
        near_floor:       bool,
        is_reflection:    bool,
        speed_ratio:      float | None,
        angle_change:     float | None,
        v_before:         np.ndarray,
        v_after:          np.ndarray,
        swing_detected:   bool = False,
        swing_confidence: float = 0.0,
    ) -> tuple[BallEvent, float]:
        """

        P0 — swing detected with high confidence → shot
             (even near a wall, wrist acceleration distinguishes a hit
              from a wall bounce)
        P1 — wall zone + reflection geometry, no player nearby, no swing
             → high-confidence wall bounce
        P2 — player nearby + swing (lower confidence)
             → shot
        P3 — player nearby, away from wall
             → shot; confidence scales with speed ratio and angle change
        P4 — floor bounce signature (vy reverses, vx stable)
             → floor bounce
        P5 — wall zone, no player
             → lower-confidence wall bounce
        P6 — wall + player (hardest case) — swing as tie-breaker
        P7 — player nearby but no strong kinematic signal
             → shot at reduced confidence
        """
        # P0 — swing with high confidence overrides everything
        if swing_detected and swing_confidence > 0.7:
            return BallEvent.SHOT, swing_confidence

        # P1
        if near_wall and is_reflection and not player_nearby and not swing_detected:
            return BallEvent.WALL_BOUNCE, 0.90

        # P2
        if player_nearby and swing_detected:
            return BallEvent.SHOT, max(0.75, swing_confidence)

        # P3
        if player_nearby and not near_wall:
            if speed_ratio is not None and speed_ratio > 1.0:
                return BallEvent.SHOT, 0.80
            if angle_change is not None and angle_change > 90:
                return BallEvent.SHOT, 0.70
            return BallEvent.SHOT, 0.60

        # P4
        if near_floor and self._vertical_bounce_check(v_before, v_after):
            return BallEvent.FLOOR_BOUNCE, 0.85

        # P5
        if near_wall and not player_nearby:
            return BallEvent.WALL_BOUNCE, 0.70

        # P6 — player near the wall (hardest case)
        if near_wall and player_nearby:
            if swing_detected:
                return BallEvent.SHOT, 0.65
            if speed_ratio is not None and speed_ratio > 1.1:
                return BallEvent.SHOT, 0.55
            return BallEvent.WALL_BOUNCE, 0.55

        # P7
        if player_nearby:
            return BallEvent.SHOT, 0.50

        return BallEvent.UNKNOWN, 0.30


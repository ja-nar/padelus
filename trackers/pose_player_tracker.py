from ultralytics import YOLO
import cv2
import numpy as np
from collections import Counter, defaultdict
from utils import get_center_of_bbox


# COCO 17-keypoint indices
KP_NOSE = 0
KP_LEFT_EYE, KP_RIGHT_EYE = 1, 2
KP_LEFT_EAR, KP_RIGHT_EAR = 3, 4
KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER = 5, 6
KP_LEFT_ELBOW, KP_RIGHT_ELBOW = 7, 8
KP_LEFT_WRIST, KP_RIGHT_WRIST = 9, 10
KP_LEFT_HIP, KP_RIGHT_HIP = 11, 12
KP_LEFT_KNEE, KP_RIGHT_KNEE = 13, 14
KP_LEFT_ANKLE, KP_RIGHT_ANKLE = 15, 16

SKELETON_EDGES = [
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
]


class PosePlayerTracker:
    """
    Returns both bounding boxes and keypoint arrays for swing analysis.
    """

    def __init__(self, model_path="models/best_pose.pt"):
        self.model = YOLO(model_path)

    def detect_frame(self, frame):
        """
        Returns:
            player_dict: {track_id: [x1, y1, x2, y2]}
            keypoints_dict: {track_id: np.array shape (17, 3)} — (x, y, conf)
        """
        results = self.model.track(frame, persist=True, conf=0.25)[0]

        player_dict = {}
        keypoints_dict = {}

        for i, box in enumerate(results.boxes):
            if box.id is None:
                continue
            track_id = int(box.id.tolist()[0])
            bbox = box.xyxy.tolist()[0]

            cls_id = int(box.cls.tolist()[0])
            cls_name = results.names.get(cls_id, "")
            if cls_name not in ("person", "player"):
                continue

            player_dict[track_id] = bbox

            if results.keypoints is not None and i < len(results.keypoints.data):
                kps = results.keypoints.data[i].cpu().numpy()  # (17, 3)
                keypoints_dict[track_id] = kps

        return player_dict, keypoints_dict

    def choose_and_filter_players(self, court_keypoints,
                                   player_detections, pose_detections,
                                   *,
                                   stitch_max_gap_frames=60,
                                   stitch_max_cost=0.25,
                                   interp_max_gap=30):
        fragments = self._build_fragments(player_detections)

        court_points = np.array(
            [(kp[1], kp[2]) for kp in court_keypoints], dtype=np.float32
        )
        court_span = float(max(
            court_points[:, 0].max() - court_points[:, 0].min(),
            court_points[:, 1].max() - court_points[:, 1].min(),
        ))

        id_map = self._stitch_fragments(
            fragments, court_span,
            max_gap_frames=stitch_max_gap_frames,
            max_cost=stitch_max_cost,
        )

        chosen_groups = self._select_top_groups(
            id_map, player_detections, court_keypoints, k=4
        )
        chosen_set = set(chosen_groups)

        keep_map = {
            tid: root for tid, root in id_map.items() if root in chosen_set
        }

        filtered_players = []
        filtered_poses = []
        for frame_idx, frame_det in enumerate(player_detections):
            fp = {}
            fk = {}
            for tid, bbox in frame_det.items():
                new_tid = keep_map.get(tid)
                if new_tid is None:
                    continue
                fp[new_tid] = bbox
                kps = pose_detections[frame_idx].get(tid)
                if kps is not None:
                    fk[new_tid] = kps
            filtered_players.append(fp)
            filtered_poses.append(fk)

        filtered_players = self._interpolate_missing_players(
            chosen_groups, filtered_players, max_gap=interp_max_gap
        )

        if len(chosen_groups) < 4:
            print(
                f"Warning: Only found {len(chosen_groups)} stitched players "
                f"(expected 4)."
            )

        return filtered_players, filtered_poses

    @staticmethod
    def normalize_ids(player_detections, pose_detections):
        """Remap tracker-assigned IDs to dense, sorted IDs starting at 1.
        Keeps player and pose detections aligned.
        """
        all_ids = set()
        for frame_detections in player_detections:
            all_ids.update(frame_detections.keys())

        id_map = {orig: i + 1 for i, orig in enumerate(sorted(all_ids))}

        new_players = []
        new_poses = []
        for frame_idx, frame_detections in enumerate(player_detections):
            frame_players = {}
            frame_poses = {}
            for orig_id, bbox in frame_detections.items():
                new_id = id_map.get(orig_id)
                if new_id is None:
                    continue
                frame_players[new_id] = bbox
                if orig_id in pose_detections[frame_idx]:
                    frame_poses[new_id] = pose_detections[frame_idx][orig_id]
            new_players.append(frame_players)
            new_poses.append(frame_poses)

        return new_players, new_poses

    def _build_fragments(self, player_detections):
        """Summarize each track_id into a lifetime record with endpoint
        positions (foot point = bbox bottom-center) and endpoint velocities.
        """
        tid_frames = defaultdict(list)
        for frame_idx, frame_det in enumerate(player_detections):
            for tid, bbox in frame_det.items():
                fx = (bbox[0] + bbox[2]) / 2.0
                fy = float(bbox[3])
                tid_frames[tid].append((frame_idx, fx, fy))

        fragments = {}
        for tid, entries in tid_frames.items():
            entries.sort(key=lambda e: e[0])
            fragments[tid] = {
                "tid": tid,
                "first_frame": entries[0][0],
                "last_frame": entries[-1][0],
                "first_pos": (entries[0][1], entries[0][2]),
                "last_pos": (entries[-1][1], entries[-1][2]),
                "velocity_last": self._endpoint_velocity(entries[-5:]),
                "velocity_first": self._endpoint_velocity(entries[:5]),
                "n_frames": len(entries),
            }
        return fragments

    @staticmethod
    def _endpoint_velocity(entries):
        """Average per-frame velocity across a short run of entries."""
        if len(entries) < 2:
            return (0.0, 0.0)
        f0, x0, y0 = entries[0]
        f1, x1, y1 = entries[-1]
        df = f1 - f0
        if df <= 0:
            return (0.0, 0.0)
        return ((x1 - x0) / df, (y1 - y0) / df)

    def _stitch_fragments(self, fragments, court_span,
                          max_gap_frames=60, max_cost=0.25,
                          overlap_tolerance=3):
        """Greedy union-find stitching. Pairs (A -> B) where B plausibly
        continues A are scored by motion-predicted distance normalized by
        court_span. Lowest cost merges first. Groups that would temporally
        conflict (co-exist for more than `overlap_tolerance` frames) are
        never merged.
        """
        tids = list(fragments.keys())
        parent = {t: t for t in tids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        group_intervals = {
            t: [(f["first_frame"], f["last_frame"])]
            for t, f in fragments.items()
        }

        candidates = []
        for a_tid, a in fragments.items():
            for b_tid, b in fragments.items():
                if a_tid == b_tid:
                    continue
                gap = b["first_frame"] - a["last_frame"]
                if gap < -overlap_tolerance or gap > max_gap_frames:
                    continue
                gap_fwd = max(0, gap)
                pred_x = a["last_pos"][0] + a["velocity_last"][0] * gap_fwd
                pred_y = a["last_pos"][1] + a["velocity_last"][1] * gap_fwd
                dx = b["first_pos"][0] - pred_x
                dy = b["first_pos"][1] - pred_y
                dist = (dx * dx + dy * dy) ** 0.5
                cost = dist / court_span if court_span > 0 else dist
                if cost > max_cost:
                    continue
                candidates.append((cost, a_tid, b_tid))

        candidates.sort(key=lambda c: c[0])

        for _, a_tid, b_tid in candidates:
            ra, rb = find(a_tid), find(b_tid)
            if ra == rb:
                continue
            if self._interval_overlap(
                group_intervals[ra], group_intervals[rb]
            ) > overlap_tolerance:
                continue
            parent[ra] = rb
            group_intervals[rb] = group_intervals[ra] + group_intervals[rb]
            group_intervals.pop(ra, None)

        return {t: find(t) for t in tids}

    @staticmethod
    def _interval_overlap(intervals_a, intervals_b):
        total = 0
        for sa, ea in intervals_a:
            for sb, eb in intervals_b:
                total += max(0, min(ea, eb) - max(sa, sb) + 1)
        return total

    def _select_top_groups(self, id_map, player_detections,
                            court_keypoints, k=4):
        court_points = np.array(
            [(kp[1], kp[2]) for kp in court_keypoints], dtype=np.int32
        )
        court_polygon = cv2.convexHull(court_points)
        expanded = self._expand_polygon(court_polygon, margin=60)

        n_frames = len(player_detections)
        sample_indices = self._get_sample_indices(n_frames)

        group_score = Counter()
        for i in sample_indices:
            for tid, bbox in player_detections[i].items():
                center = get_center_of_bbox(bbox)
                dist = cv2.pointPolygonTest(expanded, center, True)
                if dist > -40:
                    group_score[id_map.get(tid, tid)] += 1

        min_app = max(3, len(sample_indices) * 0.02)
        candidates = [(g, c) for g, c in group_score.most_common() if c >= min_app]
        return [g for g, _ in candidates[:k]]

    def _get_sample_indices(self, n_frames, max_samples=200):
        if n_frames <= max_samples:
            return list(range(n_frames))
        step = n_frames / max_samples
        return [int(i * step) for i in range(max_samples)]

    def _expand_polygon(self, polygon, margin=60):
        moments = cv2.moments(polygon)
        if moments["m00"] == 0:
            return polygon
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        expanded = []
        for point in polygon:
            px, py = point[0][0], point[0][1]
            dx, dy = px - cx, py - cy
            dist = np.sqrt(dx * dx + dy * dy)
            if dist == 0:
                expanded.append([[px, py]])
                continue
            expanded.append([[int(px + margin * dx / dist),
                              int(py + margin * dy / dist)]])
        return np.array(expanded, dtype=np.int32)

    def _interpolate_missing_players(self, chosen_players, player_detections,
                                      max_gap=15):
        """
        Fill short gaps where a chosen player disappears.
        Only interpolates bounding boxes.
        """
        n_frames = len(player_detections)

        for pid in chosen_players:
            present_frames = [
                i for i in range(n_frames) if pid in player_detections[i]
            ]
            if len(present_frames) < 2:
                continue

            for idx in range(len(present_frames) - 1):
                start = present_frames[idx]
                end = present_frames[idx + 1]
                gap = end - start

                if gap <= 1 or gap > max_gap:
                    continue

                bbox_start = np.array(player_detections[start][pid])
                bbox_end = np.array(player_detections[end][pid])

                for f in range(start + 1, end):
                    t = (f - start) / gap
                    interpolated = bbox_start + t * (bbox_end - bbox_start)
                    player_detections[f][pid] = interpolated.tolist()

        return player_detections

    @staticmethod
    def draw_skeleton(frame, pose_dict, player_dict=None, conf_thresh=0.3):
        """Draw keypoint skeletons and player ID labels on one frame."""
        for tid, kps in pose_dict.items():
            for j in range(17):
                x, y, c = kps[j]
                if c > conf_thresh:
                    cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
            for (a, b) in SKELETON_EDGES:
                if kps[a][2] > conf_thresh and kps[b][2] > conf_thresh:
                    pt1 = (int(kps[a][0]), int(kps[a][1]))
                    pt2 = (int(kps[b][0]), int(kps[b][1]))
                    cv2.line(frame, pt1, pt2, (255, 255, 0), 2)

            label_pos = None
            if player_dict is not None:
                bbox = player_dict.get(tid)
                if bbox is not None:
                    x1, y1, _, _ = map(int, bbox)
                    label_pos = (x1, y1 - 10)
            if label_pos is None:
                valid = [(int(kps[j][0]), int(kps[j][1]))
                         for j in range(17) if kps[j][2] > conf_thresh]
                if valid:
                    xs, ys = zip(*valid)
                    label_pos = (min(xs), min(ys) - 10)
            if label_pos is not None:
                cv2.putText(
                    frame,
                    f"Player ID: {tid}",
                    label_pos,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
        return frame

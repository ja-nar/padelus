"""
Streams the input video, runs pose + ball detectors, post-processes the
results, and writes a bundle directory that render.py consumes.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from analysis.artifacts import write_artifacts
from court_line_detector.manual_keypoint_selector import select_court_keypoints
from mini_court import MiniCourt
from pipeline.court_zones import zones_from_classifier
from pipeline.detection_bundle import save_bundle
from pipeline.event_classifier import PadelEventClassifier
from pipeline.overlay_table import build_overlay_table
from pipeline.postprocess import build_stats, debounce_shot_frames
from trackers import BallTracker, PosePlayerTracker
from utils.run_dir import git_sha, make_run_dir
from utils.video_utils import iter_video_frames, read_first_frame, read_video_metadata


def detect(
    input_video: str,
    *,
    pose_model: str = "models/best_pose.pt",
    ball_model: str = "models/best_ball.pt",
    out_root: str = "run_artifacts",
    tag: str | None = None,
    min_shot_interval_sec: float = 0.3,
    max_ball_speed_kmh: float = 200.0,
) -> Path:
    meta = read_video_metadata(input_video)
    fps = meta["fps"]
    frame_w, frame_h = meta["frame_size"]

    first_frame = read_first_frame(input_video)
    court_keypoints = select_court_keypoints(first_frame)
    if not court_keypoints:
        print("No court keypoints selected — exiting.")
        sys.exit(0)

    mini_court = MiniCourt(frame_w)
    pose_tracker = PosePlayerTracker(model_path=pose_model)
    ball_tracker = BallTracker(model_path=ball_model)

    player_detections: list = []
    pose_detections: list = []
    ball_detections: list = []

    for idx, frame in iter_video_frames(input_video):
        player_dict, kps_dict = pose_tracker.detect_frame(frame)
        player_detections.append(player_dict)
        pose_detections.append(kps_dict)
        ball_detections.append(ball_tracker.detect_frame(frame))

    n_frames = len(player_detections)

    #Post-processing on detection arrays 
    ball_detections = ball_tracker.interpolate_detections(ball_detections)
    player_detections, pose_detections = pose_tracker.choose_and_filter_players(
        court_keypoints, player_detections, pose_detections
    )
    player_detections, pose_detections = PosePlayerTracker.normalize_ids(
        player_detections, pose_detections
    )

    event_classifier = PadelEventClassifier(fps=fps)
    event_classifier.set_court_geometry(court_keypoints)
    shot_tuples = event_classifier.get_shots(
        ball_detections, player_detections, pose_detections
    )

    ball_shot_frames = [f for f, _, _ in shot_tuples]
    shot_confidence = {f: c for f, c, _ in shot_tuples}
    shot_hitter = {f: hid for f, _, hid in shot_tuples if hid is not None}

    ball_shot_frames, shot_confidence, shot_hitter = debounce_shot_frames(
        ball_shot_frames, shot_confidence, shot_hitter,
        video_fps=fps, min_shot_interval_sec=min_shot_interval_sec,
    )

    player_mini_court, ball_mini_court = (
        mini_court.convert_bounding_boxes_to_mini_court_coordinates(
            player_detections, ball_detections, court_keypoints
        )
    )

    speed_window_frames = max(3, int(round(0.15 * fps)))
    speed_search_frames = max(speed_window_frames + 5, int(round(0.4 * fps)))
    player_stats_df, shots_records, skipped_shots = build_stats(
        ball_shot_frames=ball_shot_frames,
        shot_hitter=shot_hitter,
        shot_confidence=shot_confidence,
        player_mini_court_detections=player_mini_court,
        ball_mini_court_detections=ball_mini_court,
        mini_court_width_px=mini_court.get_width_of_mini_court(),
        video_fps=fps,
        n_frames=n_frames,
        max_ball_speed_kmh=max_ball_speed_kmh,
        speed_window_frames=speed_window_frames,
        speed_search_frames=speed_search_frames,
    )

    shot_overlay_frames = int(fps // 2)
    overlay_table = build_overlay_table(
        ball_shot_frames=ball_shot_frames,
        shot_overlay_frames=shot_overlay_frames,
        n_frames=n_frames,
    )

    run_dir = make_run_dir(Path(out_root), tag)

    bundle_meta = {
        "input_video": input_video,
        "fps": fps,
        "frame_count": n_frames,
        "frame_size": [frame_w, frame_h],
        "source_frame_count": meta["frame_count"],
        "pose_model": pose_model,
        "ball_model": ball_model,
        "min_shot_interval_sec": min_shot_interval_sec,
        "max_ball_speed_kmh": max_ball_speed_kmh,
        "speed_window_frames": speed_window_frames,
        "speed_search_frames": speed_search_frames,
        "shot_overlay_frames": shot_overlay_frames,
        "timestamp": datetime.now().isoformat(),
        "git_sha": git_sha(),
    }
    save_bundle(
        run_dir,
        meta=bundle_meta,
        court_keypoints=court_keypoints,
        ball_detections=ball_detections,
        player_detections=player_detections,
        pose_detections=pose_detections,
        mini_court_players=player_mini_court,
        mini_court_ball=ball_mini_court,
        shots=shots_records,
        player_stats=player_stats_df,
        overlay_table=overlay_table,
        court_zones=zones_from_classifier(event_classifier),
        skipped_shots=skipped_shots,
    )

    write_artifacts(
        run_dir,
        config={
            "input_video": input_video,
            "video_fps": float(fps),
            "n_frames": n_frames,
            "pose_model": pose_model,
            "ball_model": ball_model,
            "min_shot_interval_sec": min_shot_interval_sec,
            "max_ball_speed_kmh": max_ball_speed_kmh,
            "speed_window_frames": speed_window_frames,
            "speed_search_frames": speed_search_frames,
        },
        ball_shot_frames=ball_shot_frames,
        shots=shots_records,
        skipped_shots=skipped_shots,
        ball_detections=ball_detections,
        ball_mini_court_detections=ball_mini_court,
        player_stats_df=player_stats_df,
    )

    print(f"[detect] wrote bundle to {run_dir}")
    return run_dir


def main():
    p = argparse.ArgumentParser(description="Phase 1: detection")
    p.add_argument("input_video")
    p.add_argument("--pose-model", default="models/best_pose.pt")
    p.add_argument("--ball-model", default="models/best_ball.pt")
    p.add_argument("--out-root", default="run_artifacts")
    p.add_argument("--tag", default=None)
    p.add_argument("--min-shot-interval-sec", type=float, default=0.3)
    p.add_argument("--max-ball-speed-kmh", type=float, default=200.0)
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="-v for INFO logs, -vv for per-event DEBUG logs from the classifier")
    args = p.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s: %(message)s")
        if args.verbose >= 2:
            logging.getLogger("pipeline.event_classifier").setLevel(logging.DEBUG)

    detect(
        args.input_video,
        pose_model=args.pose_model,
        ball_model=args.ball_model,
        out_root=args.out_root,
        tag=args.tag,
        min_shot_interval_sec=args.min_shot_interval_sec,
        max_ball_speed_kmh=args.max_ball_speed_kmh,
    )


if __name__ == "__main__":
    main()

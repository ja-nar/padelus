"""
Reads a bundle written by detect.py and streams the input video, writing an
annotated output video.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from mini_court import MiniCourt
from pipeline.court_zones import draw_court_zones
from pipeline.detection_bundle import load_bundle
from trackers import BallTracker, PosePlayerTracker
from utils import draw_player_stats
from utils.video_utils import iter_video_frames, read_video_metadata, video_writer


def _draw_shot_corner(frame):
    label = "SHOT"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.5, 3)
    pad = 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + tw + 20, pad + th + 20), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, label, (pad + 10, pad + th + 10),
                cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3)
    return frame


def _draw_frame_number(frame, idx):
    cv2.putText(frame, f"Frame: {idx + 1}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return frame


def render(bundle_dir: str | Path, input_video: str, output_path: str,
           fourcc: str | None = None) -> None:
    bundle = load_bundle(bundle_dir)
    meta = bundle["meta"]
    fps = meta["fps"]
    frame_w, frame_h = meta["frame_size"]
    n_frames = meta["frame_count"]

    video_meta = read_video_metadata(input_video)
    source_frame_count = meta.get("source_frame_count")
    mismatches = []
    if video_meta["frame_size"] != (frame_w, frame_h):
        vw, vh = video_meta["frame_size"]
        mismatches.append(f"frame_size: video={vw}x{vh}, bundle={frame_w}x{frame_h}")
    if source_frame_count is not None and video_meta["frame_count"] != source_frame_count:
        mismatches.append(
            f"frame_count: video={video_meta['frame_count']}, bundle={source_frame_count}"
        )
    if abs(video_meta["fps"] - fps) > 0.01:
        mismatches.append(f"fps: video={video_meta['fps']:.3f}, bundle={fps:.3f}")
    if mismatches:
        details = "\n  ".join(mismatches)
        raise ValueError(
            f"input video does not match bundle (built from "
            f"{meta.get('input_video')!r}):\n  {details}\n"
            f"Pass the same video that detect was run on, or re-run detect "
            f"on this video."
        )

    court_keypoints = bundle["court_keypoints"]
    ball_detections = bundle["ball_detections"]
    player_detections = bundle["player_detections"]
    pose_detections = bundle["pose_detections"]
    mini_court_players = bundle["mini_court_players"]
    mini_court_ball = bundle["mini_court_ball"]
    player_stats_rows = bundle["player_stats"].to_dict("records")
    overlay_table = bundle["overlay_table"]
    court_zones = bundle["court_zones"]

    mini_court = MiniCourt(frame_w)

    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    with video_writer(output_path, fps, (frame_w, frame_h), fourcc=fourcc) as writer:
        for idx, frame in iter_video_frames(input_video):
            if idx >= n_frames:
                break

            PosePlayerTracker.draw_skeleton(
                frame, pose_detections[idx], player_detections[idx]
            )
            BallTracker.draw_bbox(frame, ball_detections[idx].get(1))

            draw_court_zones(frame, court_zones)

            for (kp_id, kp_x, kp_y) in court_keypoints:
                cv2.putText(frame, str(kp_id), (kp_x + 5, kp_y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.circle(frame, (kp_x, kp_y), 5, (0, 0, 255), -1)

            mini_court.draw_mini_court(frame)
            mini_court.draw_points_on_minicourt(frame, mini_court_players[idx])
            mini_court.draw_points_on_minicourt(
                frame, mini_court_ball[idx], color=(0, 0, 255)
            )

            draw_player_stats(frame, player_stats_rows[idx])

            if idx in overlay_table.shot_corner_frames:
                _draw_shot_corner(frame)

            _draw_frame_number(frame, idx)

            writer.write(frame)

    print(f"[render] wrote {output_path}")


def main():
    p = argparse.ArgumentParser(description="Phase 2: rendering")
    p.add_argument("bundle_dir", help="Path to run_artifacts/<timestamp>/ written by detect")
    p.add_argument("input_video")
    p.add_argument("--out", default="output_videos/processed_video.mp4")
    p.add_argument("--fourcc", default=None,
                   help="4-char codec (e.g. mp4v, avc1, MJPG). Inferred from --out extension if omitted.")
    args = p.parse_args()

    render(args.bundle_dir, args.input_video, args.out, fourcc=args.fourcc)


if __name__ == "__main__":
    main()

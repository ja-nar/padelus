"""Run both phases end-to-end (detect then render) on one video.

For iterative rendering (re-run render without re-detecting), use detect.py
and render.py directly:

    python detect.py input/padel1.mp4
    python render.py run_artifacts/<stamp>/  input/padel1.mp4
"""
from __future__ import annotations

import argparse
import logging

from detect import detect
from render import render


def main():
    p = argparse.ArgumentParser(description="Run detect + render on one video")
    p.add_argument("input_video")
    p.add_argument("--pose-model", default="models/best_pose.pt")
    p.add_argument("--ball-model", default="models/best_ball.pt")
    p.add_argument("--out-root", default="run_artifacts")
    p.add_argument("--tag", default=None)
    p.add_argument("--output-video", default="output_videos/processed_video.mp4")
    p.add_argument("--fourcc", default=None,
                   help="4-char codec (e.g. mp4v, avc1, MJPG). Inferred from --output-video extension if omitted.")
    p.add_argument("--min-shot-interval-sec", type=float, default=0.3)
    p.add_argument("--max-ball-speed-kmh", type=float, default=200.0)
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="-v for INFO logs, -vv for per-event DEBUG logs from the classifier")
    args = p.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s: %(message)s")
        if args.verbose >= 2:
            logging.getLogger("pipeline.event_classifier").setLevel(logging.DEBUG)

    bundle_dir = detect(
        args.input_video,
        pose_model=args.pose_model,
        ball_model=args.ball_model,
        out_root=args.out_root,
        tag=args.tag,
        min_shot_interval_sec=args.min_shot_interval_sec,
        max_ball_speed_kmh=args.max_ball_speed_kmh,
    )
    render(bundle_dir, args.input_video, args.output_video, fourcc=args.fourcc)


if __name__ == "__main__":
    main()

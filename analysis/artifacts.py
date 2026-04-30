"""Dump per-run pipeline artifacts so two runs can be compared with a diff.

The main entry point is `dump_artifacts(...)`. It writes a timestamped folder
under `run_artifacts/` containing:

    summary.json     — top-level counts, totals, thresholds
    config.json      — input video, model paths, run parameters
    shots.csv        — one row per accepted shot (hitter, speed, opponent, ...)
    ball_track.csv   — per-frame ball position (pixels + mini-court)
    player_stats.csv — the existing player_stats_data_df, dumped verbatim
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from utils.run_dir import make_run_dir


def _bbox_center(bbox) -> tuple[float, float] | tuple[None, None]:
    if bbox is None:
        return (None, None)
    x1, y1, x2, y2 = bbox[:4]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_artifacts(
    run_dir: Path,
    *,
    config: dict[str, Any],
    ball_shot_frames: list[int],
    shots: list[dict[str, Any]],
    skipped_shots: list[dict[str, Any]],
    ball_detections: list[dict],
    ball_mini_court_detections: list[dict],
    player_stats_df,
) -> Path:
    """Write the CSV/JSON artifact set into an existing `run_dir`.

    `dump_artifacts` is a thin wrapper that creates the dir first.
    """
    # config.json
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    # shots.csv
    shot_fields = [
        "shot_idx", "start_frame", "end_frame", "hitter_id",
        "peak_speed_kmh", "opponent_id", "opponent_speed_kmh",
        "capped", "confidence",
    ]
    _write_csv(run_dir / "shots.csv", shots, shot_fields)

    # ball_track.csv
    n_frames = len(ball_detections)
    ball_rows = []
    for f in range(n_frames):
        cx, cy = _bbox_center(ball_detections[f].get(1))
        mini = ball_mini_court_detections[f].get(1)
        mx, my = (mini[0], mini[1]) if mini is not None else (None, None)
        ball_rows.append({
            "frame": f,
            "x": "" if cx is None else round(float(cx), 2),
            "y": "" if cy is None else round(float(cy), 2),
            "mini_x": "" if mx is None else round(float(mx), 2),
            "mini_y": "" if my is None else round(float(my), 2),
        })
    _write_csv(
        run_dir / "ball_track.csv",
        ball_rows,
        ["frame", "x", "y", "mini_x", "mini_y"],
    )

    # player_stats.csv
    player_stats_df.to_csv(run_dir / "player_stats.csv", index=False)

    # summary.json
    shots_per_player: dict[str, int] = {}
    speeds: list[float] = []
    capped = 0
    for s in shots:
        pid = str(s["hitter_id"])
        shots_per_player[pid] = shots_per_player.get(pid, 0) + 1
        if s.get("peak_speed_kmh") is not None:
            speeds.append(float(s["peak_speed_kmh"]))
        if s.get("capped"):
            capped += 1

    mean_speed = round(sum(speeds) / len(speeds), 2) if speeds else None
    max_speed = round(max(speeds), 2) if speeds else None

    skipped_by_reason: dict[str, int] = {}
    for s in skipped_shots:
        reason = s.get("reason", "unknown")
        skipped_by_reason[reason] = skipped_by_reason.get(reason, 0) + 1

    summary = {
        "n_frames": n_frames,
        "n_shots_filtered": len(ball_shot_frames),
        "n_shots_accepted": len(shots),
        "n_shots_skipped": len(skipped_shots),
        "shots_skipped_by_reason": skipped_by_reason,
        "shots_per_player": shots_per_player,
        "mean_shot_speed_kmh": mean_speed,
        "max_shot_speed_kmh": max_speed,
        "shots_capped": capped,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    return run_dir


def dump_artifacts(
    *,
    output_root: str | Path = "run_artifacts",
    tag: str | None = None,
    **kwargs: Any,
) -> Path:
    """Create a timestamped run dir under `output_root` and write the CSV/JSON
    artifact set into it. Thin wrapper around `write_artifacts`."""
    run_dir = make_run_dir(Path(output_root), tag)
    return write_artifacts(run_dir, **kwargs)

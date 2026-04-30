"""Shot debouncing, speed estimation, and player-stats DataFrame build.

All of this is pure post-processing on detection artifacts,
so it runs between phase 1 detection and phase 2 rendering.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

import constants
from utils import calculate_distance, convert_pixel_distance_to_meters


def _empty_stats_row() -> dict:
    row = {"frame_num": 0}
    for pid in (1, 2, 3, 4):
        row[f"player_{pid}_number_of_shots"] = 0
        row[f"player_{pid}_total_shot_speed"] = 0
        row[f"player_{pid}_last_shot_speed"] = 0
        row[f"player_{pid}_total_player_speed"] = 0
        row[f"player_{pid}_last_player_speed"] = 0
    return row


def _identify_hitter(
    frame: int,
    player_positions: dict,
    ball_pos,
    shot_hitter: dict[int, int],
) -> int:
    """Classifier-reported hitter if the classifier's choice was detected
    at this frame; nearest player to the ball otherwise."""
    if frame in shot_hitter and shot_hitter[frame] in player_positions:
        return shot_hitter[frame]
    return min(
        player_positions.keys(),
        key=lambda pid: calculate_distance(player_positions[pid], ball_pos),
    )


def debounce_shot_frames(
    ball_shot_frames: list[int],
    shot_confidence: dict[int, float],
    shot_hitter: dict[int, int],
    video_fps: float,
    min_shot_interval_sec: float = 0.3,
) -> tuple[list[int], dict[int, float], dict[int, int]]:
    """Collapse near-duplicate detections. Survivors inherit the best
    metadata from suppressed neighbors. Inputs are not modified; returns
    (filtered_frames, updated_confidence, updated_hitter)."""
    shot_confidence = dict(shot_confidence)
    shot_hitter = dict(shot_hitter)
    filtered: list[int] = []
    for f in ball_shot_frames:
        if not filtered or (f - filtered[-1]) / video_fps >= min_shot_interval_sec:
            filtered.append(f)
            continue
        kept = filtered[-1]
        if shot_confidence.get(f, 0.0) > shot_confidence.get(kept, 0.0):
            shot_confidence[kept] = shot_confidence[f]
            if f in shot_hitter:
                shot_hitter[kept] = shot_hitter[f]
        elif kept not in shot_hitter and f in shot_hitter:
            shot_hitter[kept] = shot_hitter[f]
    return filtered, shot_confidence, shot_hitter


def _peak_shot_speed_kmh(
    start_frame: int,
    end_frame: int,
    ball_mini_court_detections: list[dict],
    mini_court_width_px: float,
    video_fps: float,
    speed_window_frames: int,
    speed_search_frames: int,
) -> float:
    """Rolling-window peak speed: sample short windows right after the hit
    and return the max. Returns 0.0 if no window had valid endpoints."""
    n_ball = len(ball_mini_court_detections)
    search_end = min(start_frame + speed_search_frames, end_frame, n_ball - 1)
    window_dt = speed_window_frames / video_fps

    peak = 0.0
    for f0 in range(start_frame, search_end - speed_window_frames + 1):
        f1 = f0 + speed_window_frames
        if 1 not in ball_mini_court_detections[f0] or 1 not in ball_mini_court_detections[f1]:
            continue
        dist_px = calculate_distance(
            ball_mini_court_detections[f0][1],
            ball_mini_court_detections[f1][1],
        )
        dist_m = convert_pixel_distance_to_meters(
            dist_px, constants.LINE_WIDTH, mini_court_width_px,
        )
        speed_kmh = dist_m / window_dt * 3.6
        if speed_kmh > peak:
            peak = speed_kmh
    return peak


def build_stats(
    *,
    ball_shot_frames: list[int],
    shot_hitter: dict[int, int],
    shot_confidence: dict[int, float],
    player_mini_court_detections: list[dict],
    ball_mini_court_detections: list[dict],
    mini_court_width_px: float,
    video_fps: float,
    n_frames: int,
    max_ball_speed_kmh: float = 200.0,
    speed_window_frames: int | None = None,
    speed_search_frames: int | None = None,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Build the frame-indexed `player_stats` DataFrame and a list of
    per-shot records.

    Returns `(stats_df, shots_records, skipped_shots)`. Shots can be skipped
    when the shot frame has no detected players.
    """

    if speed_window_frames is None:
        speed_window_frames = max(3, int(round(0.15 * video_fps)))
    if speed_search_frames is None:
        speed_search_frames = max(speed_window_frames + 5, int(round(0.4 * video_fps)))

    stats_rows: list[dict] = [_empty_stats_row()]
    shots_records: list[dict] = []
    skipped_shots: list[dict] = []

    def _skip_reason(players: dict, ball: dict) -> str:
        if not players and 1 not in ball:
            return "no_players_and_no_ball"
        if not players:
            return "no_players"
        return "no_ball"

    for shot_idx in range(len(ball_shot_frames) - 1):
        start_frame = ball_shot_frames[shot_idx]
        end_frame = ball_shot_frames[shot_idx + 1]
        ball_shot_time_s = (end_frame - start_frame) / video_fps

        peak_speed = _peak_shot_speed_kmh(
            start_frame, end_frame, ball_mini_court_detections,
            mini_court_width_px, video_fps,
            speed_window_frames, speed_search_frames,
        )

        speed_measured = peak_speed > 0.0
        shot_capped = False
        if speed_measured:
            speed_of_shot = peak_speed
            if speed_of_shot > max_ball_speed_kmh:
                print(f"[WARN] Ball speed {speed_of_shot:.1f} km/h exceeds max "
                      f"({max_ball_speed_kmh} km/h) at frame {start_frame}, capping.")
                speed_of_shot = max_ball_speed_kmh
                shot_capped = True
        else:
            speed_of_shot = None

        # Identify hitter
        player_positions_start = player_mini_court_detections[start_frame]
        ball_start = ball_mini_court_detections[start_frame]
        if not player_positions_start or 1 not in ball_start:
            skipped_shots.append({
                "shot_idx": shot_idx,
                "frame": start_frame,
                "reason": _skip_reason(player_positions_start, ball_start),
            })
            continue
        hitter = _identify_hitter(
            start_frame, player_positions_start, ball_start[1], shot_hitter
        )

        # Identify opponent (independent of ball-speed measurement)
        player_positions_end = player_mini_court_detections[end_frame]
        ball_end = ball_mini_court_detections[end_frame]
        opponent_id = None
        speed_of_opponent = None
        if player_positions_end and 1 in ball_end:
            opponent_id = min(
                player_positions_end.keys(),
                key=lambda pid: calculate_distance(
                    player_positions_end[pid], ball_end[1]
                ),
            )
            if opponent_id in player_mini_court_detections[start_frame]:
                dist_px = calculate_distance(
                    player_mini_court_detections[start_frame][opponent_id],
                    player_mini_court_detections[end_frame][opponent_id],
                )
                dist_m = convert_pixel_distance_to_meters(
                    dist_px, constants.LINE_WIDTH, mini_court_width_px,
                )
                speed_of_opponent = dist_m / ball_shot_time_s * 3.6

        row = deepcopy(stats_rows[-1])
        row["frame_num"] = start_frame
        row[f"player_{hitter}_number_of_shots"] += 1
        if speed_measured:
            row[f"player_{hitter}_total_shot_speed"] += speed_of_shot
            row[f"player_{hitter}_last_shot_speed"] = speed_of_shot
        if speed_of_opponent is not None:
            row[f"player_{opponent_id}_total_player_speed"] += speed_of_opponent
            row[f"player_{opponent_id}_last_player_speed"] = speed_of_opponent
        stats_rows.append(row)

        shots_records.append({
            "shot_idx": shot_idx,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "hitter_id": hitter,
            "peak_speed_kmh": round(float(speed_of_shot), 2) if speed_measured else None,
            "opponent_id": opponent_id,
            "opponent_speed_kmh": round(float(speed_of_opponent), 2) if speed_of_opponent is not None else None,
            "capped": int(shot_capped),
            "confidence": round(float(shot_confidence.get(start_frame, 0.0)), 4),
        })

    # Last shot: count only, no speed (no next shot to pair against)
    if ball_shot_frames:
        last_frame = ball_shot_frames[-1]
        player_positions_last = player_mini_court_detections[last_frame]
        ball_last = ball_mini_court_detections[last_frame]
        if player_positions_last and 1 in ball_last:
            last_hitter = _identify_hitter(
                last_frame, player_positions_last, ball_last[1], shot_hitter
            )
            row = deepcopy(stats_rows[-1])
            row["frame_num"] = last_frame
            row[f"player_{last_hitter}_number_of_shots"] += 1
            stats_rows.append(row)

            shots_records.append({
                "shot_idx": len(ball_shot_frames) - 1,
                "start_frame": last_frame,
                "end_frame": None,
                "hitter_id": last_hitter,
                "peak_speed_kmh": None,
                "opponent_id": None,
                "opponent_speed_kmh": None,
                "capped": 0,
                "confidence": round(float(shot_confidence.get(last_frame, 0.0)), 4),
            })
        else:
            skipped_shots.append({
                "shot_idx": len(ball_shot_frames) - 1,
                "frame": last_frame,
                "reason": _skip_reason(player_positions_last, ball_last),
            })

    stats_df = pd.DataFrame(stats_rows)
    frames_df = pd.DataFrame({"frame_num": list(range(n_frames))})
    stats_df = pd.merge(frames_df, stats_df, on="frame_num", how="left").ffill()

    for pid in (1, 2, 3, 4):
        shots = stats_df[f"player_{pid}_number_of_shots"].replace(0, np.nan)
        stats_df[f"player_{pid}_average_shot_speed"] = (
            stats_df[f"player_{pid}_total_shot_speed"] / shots
        )

    if skipped_shots:
        print(f"[WARN] skipped {len(skipped_shots)}/{len(ball_shot_frames)} shots "
              f"due to missing detection data at the shot frame")

    return stats_df, shots_records, skipped_shots

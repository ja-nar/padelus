"""
Pre-compute per-frame overlay instructions from detection artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OverlayTable:
    """Per-frame overlay instructions. Every field is indexed by frame number
    so render.py can do `table.shot_corner_frames` lookups and similar.
    """
    shot_corner_frames: set = field(default_factory=set)


def build_overlay_table(
    *,
    ball_shot_frames,
    shot_overlay_frames: int,
    n_frames: int,
) -> OverlayTable:
    """Flatten debounced shots into frame-indexed overlay instructions.

    Parameters
    ----------
    ball_shot_frames : post-debounce shot frame indices
    shot_overlay_frames : linger length in frames for the "SHOT" corner
    n_frames : total video frame count, used to clip linger windows
    """
    shot_corner_frames = set()
    for sf in ball_shot_frames:
        for f in range(sf, min(sf + shot_overlay_frames, n_frames)):
            shot_corner_frames.add(f)

    return OverlayTable(shot_corner_frames=shot_corner_frames)

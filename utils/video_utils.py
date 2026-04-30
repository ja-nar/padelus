"""Streaming video I/O helpers.

The pipeline reads each video frame-by-frame in both phases to keep memory
bounded at one frame regardless of clip length.
"""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

_EXT_TO_FOURCC = {
    ".mp4": "mp4v",
    ".mov": "mp4v",
    ".mkv": "mp4v",
    ".avi": "MJPG",
}


def read_video_metadata(path: str) -> dict:
    """Open, read metadata, release. Use this when you need fps / size
    without iterating frames (e.g. to initialize a VideoWriter)."""
    cap = cv2.VideoCapture(path)
    try:
        return {
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "frame_size": (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            ),
        }
    finally:
        cap.release()


def read_first_frame(path: str) -> np.ndarray:
    """Read just the first frame (for keypoint selection / MiniCourt init)."""
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"could not read any frames from {path}")
        return frame
    finally:
        cap.release()


def iter_video_frames(path: str) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) pairs. Releases the capture on exhaustion
    or on generator close."""
    cap = cv2.VideoCapture(path)
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, frame
            idx += 1
    finally:
        cap.release()


@contextmanager
def video_writer(path: str, fps: float, frame_size: tuple[int, int],
                 fourcc: str | None = None):
    """VideoWriter as a context manager — releases on exit (incl. on error).

    If `fourcc` is None, it is inferred from the output file extension
    (`.mp4`/`.mov`/`.mkv` → mp4v, `.avi` → MJPG). Unknown extensions default
    to mp4v.
    """
    if fourcc is None:
        ext = Path(path).suffix.lower()
        fourcc = _EXT_TO_FOURCC.get(ext, "mp4v")
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    writer = cv2.VideoWriter(path, fourcc_code, fps, frame_size)
    try:
        yield writer
    finally:
        writer.release()

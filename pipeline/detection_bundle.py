"""
detect.py writes a directory containing everything render.py needs to produce
the annotated output without re-running any models.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

META_NAME = "meta.json"
COURT_KEYPOINTS_NAME = "court_keypoints.json"

_BINARY_FIELDS = [
    "ball_detections",
    "player_detections",
    "pose_detections",
    "mini_court_players",
    "mini_court_ball",
    "shots",
    "player_stats",
    "overlay_table",
    "court_zones",
    "skipped_shots",
]


def save_bundle(
    bundle_dir: Path | str,
    *,
    meta: dict[str, Any],
    court_keypoints: list,
    **fields: Any,
) -> Path:
    """Write all bundle files to `bundle_dir`.

    Unknown `fields` raise ValueError to catch typos at the call site.
    """
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / META_NAME).write_text(json.dumps(meta, indent=2, default=str))
    (bundle_dir / COURT_KEYPOINTS_NAME).write_text(
        json.dumps(court_keypoints, indent=2, default=str)
    )

    unknown = set(fields) - set(_BINARY_FIELDS)
    if unknown:
        raise ValueError(f"unexpected bundle fields: {sorted(unknown)}")

    for name in _BINARY_FIELDS:
        value = fields.get(name)
        if value is None:
            continue
        with (bundle_dir / f"{name}.pkl").open("wb") as f:
            pickle.dump(value, f)

    return bundle_dir


def load_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Load every file in `bundle_dir` into a dict keyed by field name.

    Missing optional fields are simply absent from the returned dict.
    """
    bundle_dir = Path(bundle_dir)
    bundle: dict[str, Any] = {
        "meta": json.loads((bundle_dir / META_NAME).read_text()),
        "court_keypoints": json.loads((bundle_dir / COURT_KEYPOINTS_NAME).read_text()),
    }
    for name in _BINARY_FIELDS:
        path = bundle_dir / f"{name}.pkl"
        if path.exists():
            with path.open("rb") as f:
                bundle[name] = pickle.load(f)
    return bundle

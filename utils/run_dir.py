from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path


def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "nogit"


def make_run_dir(root: Path, tag: str | None) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = f"_{tag}" if tag else ""
    run_dir = root / f"{stamp}_{git_sha()}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

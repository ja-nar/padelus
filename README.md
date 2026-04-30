# padelus

Padel match video analysis. Runs pose + ball detectors on a video, classifies shots and renders an annotated video with player skeletons, ball tracking visualisation, mini-court, and per-shot stats.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Model weights are in [models/](models/). Videos are in [input/](input/).

## Usage

The pipeline runs in two phases: **detect** writes a bundle of detections/stats to
`run_artifacts/<stamp>/`, **render** consumes a bundle and writes an annotated MP4.

### Whole workflow (detect + render)

```bash
python main.py input/padel1.mp4
```

You'll be prompted to click court keypoints on the first frame. Output goes to
[output_videos/processed_video.mp4](output_videos/).

### Rendering on an existing bundle

Re-render from an existing bundle without redoing detection:

```bash
python detect.py input/padel1.mp4
python render.py run_artifacts/<stamp>/ input/padel1.mp4 --out output_videos/v2.mp4
```

### Useful flags

- `--min-shot-interval-sec 0.3` — debounce window for shot detection
- `--max-ball-speed-kmh 200` — speed cap when computing shot speeds
- `--tag <name>` — label the run directory
- `-v` / `-vv` — INFO / per-event DEBUG logs from the event classifier

### Per-run artifacts

Every detect run creates `run_artifacts/<YYYY-MM-DD_HHMMSS>_<git_sha>/`. Alongside the binary `.pkl` bundle that render reads, each run writes a normalised, diff-friendly view (see [analysis/artifacts.py](analysis/artifacts.py)):

- `summary.json` — top-level scalars: `n_shots_accepted`, `mean_shot_speed_kmh`, `shots_per_player`, `shots_skipped_by_reason`
- `shots.csv` — one row per accepted shot (start/end frame, hitter, peak speed, opponent, confidence)
- `ball_track.csv` — per-frame ball position (pixels + mini-court)
- `config.json` — input video, model paths, thresholds the run was given

## Layout

- [detect.py](detect.py), [render.py](render.py), [main.py](main.py) — entry points
- [trackers/](trackers/) — pose + ball tracking wrappers
- [pipeline/](pipeline/) — shot classifier, court zones, post-processing, overlay table
- [court_line_detector/](court_line_detector/) — manual keypoint picker
- [mini_court/](mini_court/) — top-down court projection
- [analysis/](analysis/) — per-run CSV/JSON artifacts
- [run_artifacts/](run_artifacts/) — detection bundles (one dir per detect run)

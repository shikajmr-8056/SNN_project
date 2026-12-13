# Dataset Directory

Consolidated audio datasets and manifests for the 4 target acoustic classes (`alarms`, `sirens`, `machinery`, `impacts`).

## Layout

- `raw/<category>/` — Original unmodified recordings (5 files total across 4 categories; `alarm_clip.wav` is an excerpt of `sample.mp3`, representing **1 independent source per category**).
- `processed/<category>/` — 2-second 16 kHz mono WAV clips (319 manifest-tracked clips + 4 `*_example.wav` clips from the Stage 1 proof-of-concept script).
- `manifests/manifest.csv` — 16-column append-only manifest (`319` rows) tracking `clip_id`, `source_id`, `source_hash`, `source_group`, `clip_hash`, padding, and status.
- `manifests/backups/` — Timestamped manifest backups created prior to updates and monorepo consolidation.

## Dataset Preparation & Audit Commands

```powershell
.\.venv\Scripts\python.exe scripts/dataset/audit_dataset.py
.\.venv\Scripts\python.exe scripts/dataset/prepare_dataset.py --report-only
.\.venv\Scripts\python.exe scripts/dataset/prepare_dataset.py --dry-run
.\.venv\Scripts\python.exe scripts/dataset/prepare_dataset.py
```

## Critical Split Constraint

All clips sharing a `source_hash` or `source_group` must reside in the **same** split (train, validation, or test). With currently only 1 independent recording per category, a valid source-independent split is not yet possible; additional independent recordings (including a future `background/` non-event class) must be collected before reporting generalization metrics.

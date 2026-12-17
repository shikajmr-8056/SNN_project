# Archived Impact Dataset & Pre-4-Class Manifests

This archive preserves all original `impact` audio recordings, sliced clips, and 5-class manifest records prior to removing `impact` as an active monitoring category. Nothing was deleted.

## Contents

- `raw_impacts/` — Copy of original `dataset/raw/impacts/` (`floraphonic-metal-hit-10-193281.mp3`). Original files in `dataset/raw/impacts/` were also kept untouched.
- `processed_impacts/` — Copy of original `dataset/processed/impacts/` (`floraphonic-metal-hit-10-193281_c000.wav`, `impacts_example.wav`). Original files in `dataset/processed/impacts/` were kept untouched.
- `processed_unified_impact/` — Moved from `dataset/processed/unified/impact/` (`160` ESC-50 `glass_breaking` + `door_wood_knock` 2 s clips) so no impact audio remains in active `dataset/processed/unified/`.
- `manifests/manifest.csv` — Snapshot of the original 319-row project manifest (`dataset/manifests/manifest.csv` remains untouched on disk).
- `manifests/unified_manifest_5class_backup.csv` — Full 1,999-row 5-class unified manifest prior to removing `impact`.
- `manifests/excluded_impact_rows.csv` — The `161` impact manifest rows excluded from the active 4-class training manifest.

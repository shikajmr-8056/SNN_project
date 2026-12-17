# Dataset Directory

Consolidated audio datasets and manifests for acoustic event detection and machinery condition monitoring.

## Original Preserved Project Dataset

- `raw/<category>/` — Original unmodified recordings (`5` files across `4` target categories; `alarm_clip.wav` is an excerpt of `sample.mp3`, representing `1` independent source per category).
- `processed/<category>/` — Original 2-second 16 kHz mono WAV clips (`319` manifest-tracked clips + `4` `*_example.wav` clips).
- `manifests/manifest.csv` — Original 16-column manifest (`319` rows) **preserved untouched**.
- `manifests/backups/` — Timestamped manifest backups.

## Public Datasets Added for Source-Grouped Training

See [SOURCES_AND_LICENSES.md](SOURCES_AND_LICENSES.md) for full URLs, licenses, attribution, and limitations.

- `external/esc50/` — Extracted **ESC-50** dataset (`CC BY-NC 3.0`, selected alarm, siren, machinery, and everyday background classes; `impact` excluded from active training). Excluded from Git via `.gitignore`.
- `external/dcase2020_task2/` — Extracted **DCASE 2020 Challenge Task 2 (MIMII)** normal/abnormal subsets (`fan` `356` WAVs and `pump` `360` WAVs, `CC BY-NC-SA 4.0`). Excluded from Git via `.gitignore`.
- `manifests/unified_manifest.csv` — `1,838` active 2-second clips across 4 classes: `alarm` (`361` / `37` source groups), `siren` (`88` / `29`), `machinery` (`509` / `273`), and `background` (`880` / `373`).
- `manifests/machinery_manifest.csv` — `1,440` 2-second clips (`fan` and `pump`) split cleanly by machine ID (`train`: normal-only across IDs; `val`: `id_00, id_02` normal+abnormal; `test`: unseen `id_04, id_06` normal+abnormal).
- `archive/excluded_impact_and_5class_archive/` — Preserved copy of original `raw/impacts/`, `processed/impacts/`, moved `processed/unified/impact/`, `manifest.csv`, `unified_manifest_5class_backup.csv`, and `excluded_impact_rows.csv` (`161` excluded impact rows).

## Dataset Commands

```powershell
.\.venv\Scripts\python.exe scripts\dataset\audit_dataset.py
.\.venv\Scripts\python.exe scripts\dataset\prepare_dataset.py --report-only
.\.venv\Scripts\python.exe scripts\dataset\download_datasets.py --datasets all
.\.venv\Scripts\python.exe scripts\dataset\prepare_unified_dataset.py
```

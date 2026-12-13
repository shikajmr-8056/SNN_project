# Migration Plan — SNN_project Monorepo Consolidation

## 1. Purpose

Consolidate the Neuromorphic Acoustic Event Detection and Sound Source Localization project (`SNN_project`) and the imported web interface (`sonar-acoustic-intelligence`) into a single, maintainable monorepo while preserving all source code, datasets, experimental outputs, and Git histories from both repositories.

## 2. Pre-Migration Audit Summary

### 2.1 Repositories & Git State

- **Main repository (`c:\SNN_project`):** Branch `main` at `5bdfbef`, remote `https://github.com/shikajmr-8056/SNN_project.git`.
- **Imported frontend (`sonar-acoustic-intelligence/`):** Nested Git repository on `main` at `09f041a`, remote `https://github.com/shikajmr-8056/sonar-acoustic-intelligence.git`, clean working tree, 5 commits (`160ce3c`..`09f041a`).
- **Duplicate frontend copy (`dashboard/`):** Byte-for-byte identical to `sonar-acoustic-intelligence/` across all source, config, test, and doc files (ignoring CRLF vs LF on 6 files), without `.git/`, `.output/`, `.wrangler/`, or `.vscode/settings.json`.

### 2.2 Overlapping Python Implementations

- **Active pipeline packages (`snn/`, `audio/`, `localization/`, `tests/`, `main.py`, `prepare_dataset.py`, `audit_dataset.py`, `migrate_manifest.py`):** Configured for 16 kHz / 2 s clips (`N_MFCC=13`, `N_FFT=1024`, `HOP_LENGTH=256`), tested by `tests/test_snn.py`, `tests/test_audio.py`, `tests/test_localization.py`, `tests/test_prepare_dataset.py`.
- **Legacy `src/` tree (`src/audio/`, `src/preprocessing/`, `src/localization/`, `src/snn/`, `src/integration/`, `src/utils/`):** Earlier scaffold using `SAMPLE_RATE=22050`, `N_FFT=2048`, `HOP_LENGTH=512`, `SEGMENT_LENGTH=1.0`, referencing `dataset/` and `outputs/`. Contains minor unique utilities (`extract_zero_crossing_rate`, `extract_spectral_centroid`, `temporal_encode` stub, `localize_multiple_sources` stub, `detect_and_localize` prototype) not yet merged into the active packages.
- **Legacy root scripts:** `encode_spikes.py`, `extract_clip.py`, `extract_feature.py`, `inspect_audio.py`, `prepare_example.py`, `test_snn.py`, `test_spikes_layer.py`.
- **Streamlit skeleton:** `app/dashboard.py` (file-upload skeleton; classification and localization marked TODO).

### 2.3 Datasets & Experimental Outputs

- `sounds/original/` and `dataset/raw/` hold the exact same 5 files (verified by SHA-256).
- `sounds/prepared/*_example.wav` and `dataset/processed/examples/*_example.wav` hold the exact same 4 WAV files (verified by SHA-256).
- `sounds/prepared/` additionally holds 319 prepared 2-second 16 kHz mono WAV clips, `manifest.csv` (319 rows, 16 columns), and 2 timestamped manifest backups.
- `results/reports/*.npy` and `outputs/results/{mfcc_examples,spike_examples}/*.npy` hold the exact same 8 NumPy arrays (verified by SHA-256).
- No trained model checkpoints (`.pth` / `.pt`) exist.

### 2.4 Zero-Byte & Root Artifact Files

- `feature` (0 bytes, commit `b2218a9`): accidental empty file.
- `test_` (0 bytes, commit `b2218a9`): accidental empty file.
- `pico_blink` (0 bytes, commit `5bdfbef`): empty firmware placeholder — relocate to `hardware/firmware/pico_blink` to record incomplete firmware status without fabrication.
- Root `package-lock.json` (86 bytes, `{"name": "snn_web"}`): accidental empty lockfile outside frontend; remove after backup.
- Root `.hintrc` (384 bytes): duplicate of `sonar-acoustic-intelligence/.hintrc`; remove from root (canonical copy kept in `frontend/.hintrc`).

## 3. Pre-Migration Baseline Results

- **Python unit tests** (`.\.venv\Scripts\python.exe -m unittest tests.test_snn tests.test_localization tests.test_audio tests.test_prepare_dataset -v`): **31 passed** (`OK`, 5.778 s).
- **Dataset report** (`.\.venv\Scripts\python.exe prepare_dataset.py --report-only`): **319 manifest rows**, 4 untracked example WAVs.
- **Dataset audit** (`.\.venv\Scripts\python.exe main.py audit`): **5 source files**, 0 errors, 10.6 min total.
- **Frontend tests** (`sonar-acoustic-intelligence`, `npm test` / `vitest run`): **6 test files, 20 tests passed**.
- **Frontend TypeScript check** (`tsc --noEmit`): **exit 0**.
- **Frontend production build** (`npm run build`): **exit 0** (client, SSR, Nitro).
- **GSD workspace validators** (`.\scripts\validate-all.ps1`): **all 5 validators passed**, 0 errors.

## 4. Target Migration Mapping

| Original Path | Destination | Action |
|---|---|---|
| `sonar-acoustic-intelligence/` | `frontend/` | Import via `git subtree add --prefix=frontend` preserving 5-commit history |
| `dashboard/` | — | Remove after verifying 100% parity with `frontend/` (snapshot backed up) |
| `.hintrc`, `package-lock.json` (root) | — | Remove redundant/accidental root web files (snapshot backed up) |
| `app/dashboard.py` | `scripts/development/streamlit_dashboard.py` | Relocate legacy Streamlit skeleton and update imports |
| `snn/`, `audio/`, `localization/` | `snn/src/acoustic_snn/` | Consolidate into installable package `acoustic_snn` with `snn/pyproject.toml` |
| `src/` (unique utilities) | `snn/src/acoustic_snn/` | Merge unique helpers (`extract_zero_crossing_rate`, `extract_spectral_centroid`, stubs), then remove legacy `src/` |
| `main.py` | `main.py` + `snn/src/acoustic_snn/pipeline.py` | Keep thin root CLI wrapper delegating to `acoustic_snn` |
| `audit_dataset.py`, `prepare_dataset.py`, `migrate_manifest.py`, `prepare_example.py`, `extract_clip.py` | `scripts/dataset/` | Relocate and update project-root / `dataset/` path resolution |
| `inspect_audio.py` | `scripts/diagnostics/inspect_audio.py` | Relocate and update imports to `acoustic_snn` |
| `extract_feature.py`, `encode_spikes.py` | `scripts/development/` | Relocate standalone legacy scripts and update paths to `dataset/` & `outputs/` |
| `test_snn.py`, `test_spikes_layer.py` | `snn/tests/` | Relocate standalone smoke scripts (`smoke_snn_env.py`, `smoke_spikes_layer.py`) |
| `tests/test_*.py` | `snn/tests/` | Move SNN/audio/localization/dataset tests into `snn/tests/` with package imports |
| `sounds/original/`, `dataset/raw/` | `dataset/raw/` | Deduplicate and consolidate 5 original recordings |
| `sounds/prepared/*.wav`, `dataset/processed/examples/` | `dataset/processed/` | Consolidate 319 prepared clips + 4 example WAVs |
| `sounds/prepared/manifest*.csv` | `dataset/manifests/` | Relocate `manifest.csv` (updating `source_file` to `dataset\raw\...`) + backups |
| `results/reports/*.npy`, `outputs/results/` | `outputs/results/` | Consolidate 8 `.npy` outputs; remove redundant `results/` |
| `pico_blink` | `hardware/firmware/pico_blink` | Preserve empty firmware placeholder in hardware workspace |
| `feature`, `test_` | — | Remove accidental 0-byte root files (preserved in backup) |
| `sonar-acoustic-intelligence/docs/telemetry-protocol.md`, `sonar_bridge_example.py` | `shared/protocols/websocket/` | Canonical protocol location; keep pointer in `frontend/docs/` |
| `backend/` (new structure) | `backend/app/`, `backend/README.md` | Establish clean architectural boundary & design docs without fake code |
| `hardware/` (new structure) | `hardware/README.md`, `docs/hardware/` | Establish firmware/electronics layout & honest status docs |
| `.agent/`, `.agents/`, `.gemini/`, `.gsd/`, `.vscode/`, `adapters/`, `scripts/validate-*.ps1`, `PROJECT_RULES.md`, `GSD-STYLE.md`, `VERSION`, `model_capabilities.yaml` | Retained in place | Preserve GSD tooling and editor configs |

## 5. Rollback Procedure

1. **Git rollback:** `git reset --hard backup/pre-restructure` (restores tracked files to `5bdfbef`).
2. **Full workspace + untracked/ignored rollback:** Restore from the verified backup snapshot and bundles located outside the repository:
   - `SNN_project.bundle` (`git clone` or `git fetch` to restore all refs)
   - `sonar-acoustic-intelligence.bundle` (full 5-commit frontend history)
   - `workspace_snapshot/` (complete pre-migration file tree excluding caches/venvs).

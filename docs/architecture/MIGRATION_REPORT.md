# Migration Report — SNN_project Monorepo Consolidation

**Date:** 2026-12-13  
**Main Branch Base:** `5bdfbef`  
**Frontend Subtree Base:** `09f041a` (`sonar-acoustic-intelligence`)  
**Backup Branch (local only):** `backup/pre-restructure`

## 1. Summary of Consolidation

- Imported `sonar-acoustic-intelligence/` into `frontend/` via `git subtree add --prefix=frontend`, preserving all 5 upstream commits (`160ce3c`..`09f041a`) inside `SNN_project` Git history.
- Verified `dashboard/` was byte-for-byte identical to `sonar-acoustic-intelligence/` across source, config, test, and doc files (ignoring CRLF/LF on 6 files) and removed the duplicate `dashboard/` directory as well as redundant root `.hintrc` and 86-byte root `package-lock.json`.
- Consolidated `snn/`, `audio/`, `localization/`, and unique helpers from legacy `src/` into the installable `acoustic_snn` Python package under `snn/src/acoustic_snn/` (`snn/pyproject.toml`), preserving all 16 kHz / MFCC / spike-encoding / LIF / TDOA equations and parameters.
- Consolidated duplicate datasets (`sounds/` + `dataset/`) into `dataset/{raw,processed,manifests}` (`5` original files, `323` WAV files including `319` manifest-tracked clips + `4` example WAVs, `manifest.csv` + `backups/`).
- Consolidated duplicate experimental outputs (`results/` + `outputs/`) into `outputs/results/{mfcc_examples,spike_examples}/` (`8` `.npy` files).
- Relocated root utility scripts to `scripts/{dataset,diagnostics,development}/`, unit/smoke tests to `snn/tests/`, and added monorepo integration tests in `tests/integration/test_monorepo_imports.py`.
- Preserved empty `pico_blink` at `hardware/firmware/pico_blink` and documented `hardware/` and `backend/` boundaries without fabricating firmware or backend servers.
- Consolidated canonical WebSocket protocol spec & bridge example into `shared/protocols/websocket/` and documented proposed USB CDC targets in `shared/protocols/usb/README.md`.

## 2. Baseline vs. Post-Migration Validation

| Check | Baseline Result | Post-Migration Result |
|---|---|---|
| Python unit tests | `31` passed (`tests.test_*`) | `31` passed (`snn/tests`) |
| Monorepo integration tests | N/A | `3` passed (`tests/integration`) |
| `prepare_dataset.py --report-only` | `319` manifest rows, `4` untracked example WAVs | `319` manifest rows, `4` untracked example WAVs |
| `main.py audit` | `5` files, `0` errors, `10.6` min | `5` files, `0` errors, `10.6` min |
| `main.py pipeline` (Stages 1–4) | — | All 4 stages passed; LIF output `(1260, 8)` |
| Frontend `vitest run` | `6` files, `20` tests passed | `6` files, `20` tests passed |
| Frontend `tsc --noEmit` | Exit `0` | Exit `0` |
| Frontend `vite build` | Exit `0` | Exit `0` |
| Frontend `eslint .` | Not run | Exit `1` (`205` pre-existing Prettier formatting errors, `6` warnings; CRLF normalized to LF via `frontend/.gitattributes`) |
| GSD validators (`validate-all.ps1`) | `5` validators passed (`0` errors) | `5` validators passed (`0` errors, `10` scripts) |

## 3. Rollback

- Local Git branch `backup/pre-restructure` preserves the pre-migration commit `5bdfbef`.
- Offline recoverable bundles (`SNN_project.bundle`, `sonar-acoustic-intelligence.bundle`) and a full workspace snapshot excluding caches/venvs are stored outside the working tree in the agent scratch backup directory.

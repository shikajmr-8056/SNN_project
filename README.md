# Neuromorphic Acoustic Event Detection and Sound Source Localization Using Spiking Neural Networks

Monorepo for an intelligent acoustic monitoring system combining **Spiking Neural Networks (snnTorch / PyTorch)**, **Time Difference of Arrival (TDOA) localization**, and the **SONAR** 3D WebGL monitoring interface, targeting a **Raspberry Pi Pico 2 W + 4 x INMP441** microphone array.

---

## Current Development Status

| Component | Status | Details |
|---|---|---|
| **Web Dashboard (`frontend/`)** | Implemented & builds | React 19, TanStack Start, Three.js, Tailwind v4, Vitest (`20` tests pass). Includes built-in simulation link and WebSocket / Web Serial / Web Audio adapters. |
| **SNN & DSP Engine (`snn/`)** | Implemented (offline) | Installable package `acoustic_snn`: 16 kHz MFCC extraction, rate/latency spike encoding, 2-layer `LIFClassifier`, 2-channel GCC-PHAT & cross-correlation (`31` unit tests pass). |
| **Dataset Pipeline (`scripts/dataset/`)** | Implemented & tested | Safe, idempotent 2 s 16 kHz clip slicing, SHA-256 source/clip tracking, 16-column `dataset/manifests/manifest.csv` (`319` prepared clips from `5` files / `1` independent source per class). |
| **Model Training** | Not started | Requires collecting >= 5–10 independent recordings per category + background class and implementing a source-grouped DataLoader. **No trained `.pth` model exists yet.** |
| **Backend Service (`backend/`)** | Planned (not built) | Boundary and roadmap documented; minimal WebSocket example exists in `shared/protocols/websocket/sonar_bridge_example.py`. |
| **Pico 2 W Firmware (`hardware/`)** | Incomplete | Only 0-byte `hardware/firmware/pico_blink` placeholder exists; RP2350 PIO/DMA/USB CDC firmware not yet implemented. |

---

## System Architecture

```text
4 x INMP441 Microphones ──(I2S)──► Raspberry Pi Pico 2 W (RP2350)
                                          │
                          USB CDC Serial (framed binary audio)
                                          ▼
                                   Python Backend
                         ┌────────────────┴────────────────┐
                         ▼                                 ▼
              SNN Classification                  Sound Localization
            (acoustic_snn.networks)          (acoustic_snn.localization)
                         └────────────────┬────────────────┘
                                          ▼
                              Event & Alert Manager
                                          │
                                  WebSocket (JSON)
                                          ▼
                            SONAR Web Dashboard (frontend/)
```

See [docs/architecture/SYSTEM_ARCHITECTURE.md](docs/architecture/SYSTEM_ARCHITECTURE.md), [docs/architecture/FOLDER_STRUCTURE.md](docs/architecture/FOLDER_STRUCTURE.md), and [shared/protocols/websocket/telemetry-protocol.md](shared/protocols/websocket/telemetry-protocol.md).

---

## Repository Structure

- `frontend/` — SONAR React + Three.js web dashboard (`npm run dev`, `npm test`, `npm run build`)
- `backend/` — Planned Python FastAPI + pyserial + WebSocket backend service
- `snn/` — Consolidated Python package `acoustic_snn` (`snn/src/acoustic_snn/`, `snn/tests/`, `snn/pyproject.toml`)
- `hardware/` — Raspberry Pi Pico 2 W + 4 x INMP441 hardware workspace
- `shared/protocols/` — Canonical WebSocket and proposed USB CDC protocol docs
- `dataset/` — Raw recordings (`raw/`), prepared 2 s clips (`processed/`), and `manifests/manifest.csv`
- `models/` — Model checkpoints (`checkpoints/`) and exported weights (`exported/`)
- `outputs/` — Generated MFCC/spike `.npy` arrays (`results/`), plots, reports, logs
- `scripts/` — Dataset preparation/audit, diagnostics, setup/start scripts, GSD validators
- `tests/integration/` — Monorepo integration tests
- `docs/` — Architecture, hardware, API, and migration documentation

---

## Installation & Quick Start (Windows PowerShell)

### 1. Python Environment & `acoustic_snn` Package

```powershell
.\.venv\Scripts\Activate.ps1
.\scripts\setup.ps1
```

Or manually:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .\snn
```

### 2. Run Dataset Audit & Preparation

```powershell
.\.venv\Scripts\python.exe scripts\dataset\audit_dataset.py
.\.venv\Scripts\python.exe scripts\dataset\prepare_dataset.py --report-only
.\.venv\Scripts\python.exe scripts\dataset\prepare_dataset.py --dry-run
.\.venv\Scripts\python.exe scripts\dataset\prepare_dataset.py
```

### 3. Run the Proof-of-Concept SNN Pipeline (Stages 1–4)

```powershell
.\.venv\Scripts\python.exe main.py pipeline
```

### 4. Run Python Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s snn\tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests\integration -v
```

### 5. Run the Frontend Dashboard (SONAR)

```powershell
cd frontend
npm run dev
```

Frontend verification commands:

```powershell
cd frontend
npm test
.\node_modules\.bin\tsc.cmd --noEmit
npm run build
```

---

## Known Limitations

1. **Dataset imbalance & single independent source per class:** `dataset/raw/` contains 5 files where `alarm_clip.wav` is an excerpt of `sample.mp3`, leaving **1 independent source per category** (`alarms`: 281 clips, `sirens`: 8 clips, `machinery`: 29 clips, `impacts`: 1 clip). Train/val/test splitting must be grouped by `source_group` / `source_hash` once additional independent recordings are collected.
2. **No background / no-event class yet:** Training on 4 event classes alone forces every sound into one of those 4 labels.
3. **No live hardware streaming yet:** Pico 2 W PIO/DMA I2S firmware, USB CDC binary framing, and the Python backend bridge are not yet built; live 4-channel localization calibration is pending hardware assembly.

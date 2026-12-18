# Neuromorphic Acoustic Event Detection and Sound Source Localization Using Spiking Neural Networks

Monorepo for a real-time acoustic monitoring prototype combining **Spiking Neural Networks (snnTorch / PyTorch)**, a **Python Starlette + WebSocket backend** reading your **laptop microphone**, and the **SONAR** 3D WebGL dashboard — while keeping a clean hardware transport boundary for a future **Raspberry Pi Pico 2 W + 4 x INMP441** microphone array.

> **Important Prototype Disclaimer:** This system is a research and engineering prototype evaluated on limited public audio subsets. It is **not** a certified life-safety alarm or industrial fault diagnostic device.

---

## Current Development Status

| Component | Status | Details |
|---|---|---|
| **Web Dashboard (`frontend/`)** | Implemented & verified | React 19, TanStack Start, Three.js, Tailwind v4. Two monitoring modes (**Alarm & Siren Priority** and **Machine Monitoring**), WebSocket (`LIVE` laptop mic mode), Pico serial controls, and clearly labelled `SIMULATION` demo mode. |
| **Live Backend (`backend/`)** | Implemented & verified | Starlette + Uvicorn + WebSockets + `BrowserMicTransport` / `LaptopMicTransport`, `/api/serial/*` endpoints, `/api/config` monitoring mode switching, and alert hysteresis lifecycle. |
| **Mode 1 Priority SNN (`snn/`)** | Trained & evaluated | Active 3-class `SpikingSpectroTemporalSNN` (`alarm`, `siren`, `background`; checkpoint `event_snn_priority`) trained on source-group-split ESC-50 + FSD50K (PP-verified) + UrbanSound8K + SESA + DCASE normal clips (`90.84%` held-out test accuracy). Legacy 5-class checkpoints with `impact` are archived/rejected. |
| **Mode 2 Machinery SNN (`snn/`)** | Trained & evaluated | Per-machine supervised `SpikingConvClassifier` (`normal` vs `abnormal`; checkpoints `machinery_snn/fan` and `machinery_snn/pump`) trained on DCASE 2020 Task 2 `fan` and `pump`. Both profiles are honestly flagged `experimental` due to cross-machine-ID generalization limits (the older `MachineryAnomalyAutoencoder` was a conventional ReLU autoencoder, not an SNN). |
| **Localization & Pico 2 W (`hardware/`)** | Firmware compiled & decoder verified; physical hardware pending | Single laptop mic is mono (`azimuth: null` -> `DIRECTION UNAVAILABLE`). RP2350 PIO/DMA 4-channel I2S firmware (`hardware/firmware/build/snn_pico_i2s.uf2`), `SNNA` v1 USB CDC binary decoder, and 360° SRP-PHAT localization (`8.5 cm x 9.5 cm`) are implemented and tested against mocked USB streams; physical board flashing & capture are pending USB connection. |

---

## System Architecture

```text
Laptop Microphone (mono, working now via sounddevice)
   OR (Pico USB CDC) 4 x INMP441 Mics ──(I2S/PIO/DMA)──► Pico 2 W ──(USB CDC SNNA v1)──► PicoUsbCdcTransport
                                                                                  │
                                                                                  ▼
                                                                    Python Backend (backend/)
                                                              ┌───────────────────┴───────────────────┐
                                                              ▼                                       ▼
                                               Event SNN + Machinery AE                Mono -> Direction Unavailable
                                                (acoustic_snn.inference)               Future 4-ch -> GCC-PHAT TDOA
                                                              └───────────────────┬───────────────────┘
                                                                                  ▼
                                                                      Event & Alert Lifecycle
                                                                                  │
                                                                          WebSocket (JSON)
                                                                                  ▼
                                                                    SONAR Dashboard (frontend/)
```

See [docs/architecture/SYSTEM_ARCHITECTURE.md](docs/architecture/SYSTEM_ARCHITECTURE.md), [docs/api/API_OVERVIEW.md](docs/api/API_OVERVIEW.md), and [shared/protocols/websocket/telemetry-protocol.md](shared/protocols/websocket/telemetry-protocol.md).

---

## Beginner Step-by-Step Guide (Windows PowerShell)

All commands below assume you open PowerShell inside `c:\SNN_project`.

### 1. Install Dependencies

Python environment (`.venv` already configured; install/refresh dependencies if needed):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .\snn
```

Frontend dependencies (`frontend/`):

```powershell
Push-Location frontend
npm install
Pop-Location
```

### 2. Prepare Public Datasets (Optional — Already Prepared Locally)

Existing `dataset/raw/`, `dataset/processed/`, and `dataset/manifests/manifest.csv` are preserved untouched. To re-download public subsets (ESC-50, SESA `casual`, FSD50K PP-predominant alarms/sirens/background, UrbanSound8K `siren`/background, and DCASE 2020 `fan`/`pump`) or rebuild `dataset/manifests/mode1_priority_manifest.csv` and `dataset/manifests/machinery_manifest.csv`:

```powershell
.\.venv\Scripts\python.exe scripts\dataset\download_datasets.py
.\.venv\Scripts\python.exe scripts\dataset\prepare_mode_datasets.py
```

Dataset sources, URLs, licenses, and provenance limitations are documented in [dataset/SOURCES_AND_LICENSES.md](dataset/SOURCES_AND_LICENSES.md).

### 3. Train and Evaluate Models (CPU-Friendly for 8 GB RAM)

Both trainers split strictly by `source_group` / `source_file` (no recording appears across train/validation/test) and save weights + evaluation reports separately:

```powershell
# Train Mode 1 Alarm & Siren Priority SNN -> models\checkpoints\event_snn_priority\
.\.venv\Scripts\python.exe -m acoustic_snn.training.train_mode1_snn --epochs 32 --overwrite

# Train Mode 2 Machinery Condition SNNs -> models\checkpoints\machinery_snn\
.\.venv\Scripts\python.exe -m acoustic_snn.training.train_mode2_snn --machines fan pump --epochs 24 --overwrite
```

### 4. Start the Backend and Dashboard in Two Separate Terminals

**Terminal 1 — Python Backend (Laptop Mic + SNN + WebSocket on port `8765`):**

```powershell
.\scripts\start_backend.ps1
```

*(Or run directly: `.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8765`)*

**Terminal 2 — SONAR Frontend Dashboard (Vite dev server on port `8080`):**

```powershell
Push-Location frontend
npm run dev
Pop-Location
```

Then open **http://localhost:8080** in your browser.

### 5. Select and Test the Laptop Microphone in SONAR

1. In the **HARDWARE LINK** panel on the dashboard:
   - **LAPTOP / USB MIC:** Captures your selected browser microphone via Web Audio (`getUserMedia`) and streams real PCM audio frames over WebSocket directly into the Python SNN backend.
   - **PICO USB ARRAY:** Shows Pico serial port selector (`SCAN`), baud rate selector (`921600`), and **CONNECT / DISCONNECT**. Once flashed with `hardware/firmware/build/snn_pico_i2s.uf2` and connected via USB CDC, streams 4-channel 16 kHz `SNNA` v1 packets for live SNN classification + 360° SRP-PHAT azimuth (`azimuth_deg`, `uncertainty_deg`, `loc_confidence`). Without an attached board, reports real COM-port status/errors without simulation.
   - **SIMULATE:** Runs synthetic scripted demo traffic (`SIMULATION` badge) and is never presented as real hardware.
2. Confirm the **Backend WebSocket address** (`ws://localhost:8765`), pick your microphone, choose **SELECT MONITORING MODE**:
   - **ALARM & SIREN PRIORITY** (Mode 1: detects `alarm`, `siren`, `background`, `unknown`)
   - **MACHINE MONITORING** (Mode 2: choose a supported machine — `FAN` or `PUMP`, marked `EXPERIMENTAL` — detects `Normal operation` vs `Possible abnormal machine sound`)
   and click **CONNECT**.
3. Speak or play a recorded alarm, siren, or machinery clip near your mic and observe **ACOUSTIC EVENT INTELLIGENCE**, **ACTIVE ALERTS**, and **2D/3D RADAR** (`DIRECTION UNAVAILABLE` is expected for mono mic input).
4. Optional mic hardware check via CLI before opening the dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
   ```

---

## What Each Dashboard State and Alert Means

| Display Label | Condition / Rule | Alert Behavior |
|---|---|---|
| `Alarm detected` | Mode 1 SNN predicts `alarm` above confidence/margin gates | **High alert** after confirmation windows; resolves cleanly after clearing windows |
| `Siren detected` | Mode 1 SNN predicts `siren` above confidence/margin gates | **High alert** after confirmation windows; resolves cleanly after clearing windows |
| `Normal operation (fan/pump)` | Mode 2 Machinery SNN predicts `normal` (score < threshold) | **No fault alert raised** |
| `Possible abnormal machine sound` | Mode 2 Machinery SNN predicts `abnormal` (score >= threshold) | **Warning alert** after confirmation windows (indicates anomaly vs normal training data, not specific fault cause) |
| `Unsupported / unknown machine` | Mode 2 active, but no validated model exists for the selected machine | **No fault alert** (never classifies an unsupported machine as healthy or faulty) |
| `Monitoring — no target event` | Audio RMS below silence threshold or Mode 1 predicted as `background` | Normal monitoring state |
| `Unknown / uncertain` | Model confidence or top-2 margin below threshold | No emergency alert forced |
| `Model not ready` | Required checkpoint missing or incompatible | Live audio RMS/spectrum still streams; no fake labels |
| `Monitoring unavailable` | Mic/hardware stream stopped or WebSocket disconnected | Indicates lost signal — never misreports that an active alarm stopped |
| `DIRECTION UNAVAILABLE` | Single mono laptop microphone (`azimuth: null`) | Honest unknown direction (never shows simulated degrees as real) |

**Single-label limitation:** Each 2-second window outputs one primary label (`multi_label_supported: false`); overlapping events (e.g., an alarm while machinery is running) are not yet independently unmixed, although the WebSocket message schema includes `secondary_events: []` for future expansion.

---

## Raspberry Pi Pico 2 W Hardware Integration & Flashing

The live backend isolates audio sources behind the abstract `AudioTransport` interface (`backend/app/devices/transports/base.py`):

- **Laptop fallback:** `BrowserMicTransport` / `LaptopMicTransport` (`sounddevice` mono stream -> `azimuth = null`).
- **Pico 2 W 4-channel array (`hardware/`):** `PicoUsbCdcTransport` decodes `SNNA` v1 2,068-byte binary frames (`backend/app/devices/protocols/usb_audio.py`) from the compiled RP2350 PIO/DMA firmware (`hardware/firmware/build/snn_pico_i2s.uf2`) and feeds synchronized `(N, 4)` frames into both `EventPredictor` and `ArrayLocalizer360` (`8.5 cm x 9.5 cm` calibrated geometry).
- **Flashing & wiring:** See [hardware/README.md](hardware/README.md) and [docs/hardware/WIRING_CONFIGURATION.md](docs/hardware/WIRING_CONFIGURATION.md).

Software integration (firmware `.uf2` compilation, USB `SNNA` decoder, and synthetic 4-ch localization) is verified; live physical board capture remains unverified until flashed and connected via USB cable.

---

## Verification Commands

```powershell
# SNN unit tests
.\.venv\Scripts\python.exe -m unittest discover -s snn\tests -v

# Backend lifecycle, transport & API/WebSocket tests
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v

# Monorepo imports & trained-model end-to-end integration tests
.\.venv\Scripts\python.exe -m unittest discover -s tests\integration -v

# Frontend tests, TypeScript check & production build
Push-Location frontend
npm test
.\node_modules\.bin\tsc.cmd --noEmit
npm run build
Pop-Location
```

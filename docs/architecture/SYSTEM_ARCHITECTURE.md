# System Architecture

## 1. Current Laptop-Microphone Architecture & Future Pico Pathway

```text
[CURRENT LIVE PROTOTYPE — ALL REAL SOURCES FEED ONE COMMON BACKEND]
  Source 1: Laptop / USB Mic in Browser (getUserMedia PCM -> WebSocket binary -> BrowserMicTransport)
  Source 2: Backend Host Mic in Python (sounddevice -> LaptopMicTransport)
  Source 3: Pico 2 W USB Array (Hardware assembled; Pico integration/testing pending -> PicoUsbCdcTransport)
          |
          v  (16 kHz mono ring buffer, 2.0 s window, 0.25 s hop)
Python Backend (backend/app/)               [Implemented: Starlette + Uvicorn]
  ├── Ring Buffer & Telemetry (20 Hz)
  ├── acoustic_snn.inference.EventPredictor
  │     ├── Event SNN (alarm, siren, machinery, background; plus unknown/silence gating)
  │     └── Machinery Anomaly AE (per-machine normal-only: fan, pump)
  ├── EventLifecycleManager (confirm/persist/resolve/disconnect)
  └── Direction = null ("Direction unavailable" for mono input)
          |  WebSocket JSON (ws://127.0.0.1:8765)
          v
SONAR Web Dashboard (frontend/)             [Implemented: React + Three.js]

[FUTURE PICO HARDWARE PATHWAY — NOT YET CONNECTED]
Pico 2 W + 4 x INMP441 Microphones
  -> USB CDC Serial (framed 4-ch binary audio)
  -> PicoUsbCdcTransport (AudioTransport interface)
  -> SNN Classification + 4-ch TDOA Localization
  -> WebSocket -> SONAR Dashboard
```

## 2. Audio -> SNN Unified Processing Path

Training (`AcousticSpikeDataset`) and live inference (`EventPredictor`) share the exact same functions in `snn/src/acoustic_snn/preprocessing/pipeline_transform.py`:

```text
raw audio -> mono 16 kHz 2 s window (32,000 samples)
          -> MFCC (n_mfcc=13, n_fft=1024, hop_length=256 -> shape (13, 126))
          -> Z-score using training-only mean/std -> sigmoid to (0, 1)
          -> spike encoding -> LIFClassifier -> rate-normalized output spike scoring + membrane tie-break
```

## 3. Architectural Invariants

1. **Mono direction honesty:** Single-channel laptop audio never estimates or fakes direction (`azimuth: null` -> `"DIRECTION UNAVAILABLE"`).
2. **Machinery condition separation:** Normal machinery (`fan`, `pump`) shows `"Normal machinery operation"` with **no fault alert**. Unconfigured machines show `"Machine condition unavailable"`.
3. **Disconnect safety:** Audio/backend disconnection emits `"Monitoring unavailable"` (`hardware_connected: false`) and never claims an ongoing alarm stopped.
4. **Source-independent splits:** Event SNN splits group strictly by `source_group`/`source_hash`; machinery anomaly detectors train strictly on `normal` recordings and evaluate on unseen machine IDs (`id_04`, `id_06`).

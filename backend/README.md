# Backend Service (`backend/`)

Live Python acoustic monitoring backend built with **Starlette + Uvicorn + WebSockets + `sounddevice`**, consuming the consolidated `acoustic_snn` package.

## Implemented Modules

- `backend/app/config.py` — Sample rate (`16 kHz`), window (`2.0 s`), hop (`0.25 s`), silence/unknown thresholds (`0.35 / 0.06`), alert hysteresis (`confirm_windows=2`, `clear_windows=6`), and machine profile (`none`, `fan`, `pump`).
- `backend/app/devices/transports/`
  - `base.py` — Unified `AudioTransport` interface shared across all audio sources.
  - `browser_mic.py` — Browser microphone transport (`BrowserMicTransport`) accepting binary float32 PCM over WebSocket, resampling (`48/44.1 kHz -> 16 kHz`) into the shared ring buffer.
  - `laptop_mic.py` — Real-time `sounddevice` mono `16 kHz` backend host microphone capture and device enumeration.
  - `file_stream.py` — Deterministic WAV/array replay transport for reproducible testing.
  - `pico_usb.py` — Serial port enumeration (`list_serial_ports`) and `PicoUsbCdcTransport` interface for the assembled Pico 2 W + 4 x INMP441 hardware (`"Hardware assembled; Pico integration/testing pending"`; firmware & binary decoder not yet implemented).
- `backend/app/alerts/lifecycle.py` — `EventLifecycleManager` (confirmation hysteresis, persistence, cooldown/resolution, disconnect = `"Monitoring unavailable"`, normal/unavailable machinery never triggers fault alerts).
- `backend/app/services/monitor.py` — `AcousticMonitorService` (2-second ring buffer, ~20 Hz waveform/spectrum/dBFS telemetry, `0.25 s` inference hop, bidirectional WebSocket control + PCM ingest + JSON detection broadcast).
- `backend/app/main.py` — ASGI server exposing `GET /api/health`, `GET /api/devices`, `GET /api/serial/ports`, `POST /api/serial/connect`, `POST /api/serial/disconnect`, `GET|POST /api/config`, and `WebSocket /ws` (and `/`).

## Running Locally (Windows PowerShell)

```powershell
.\scripts\start_backend.ps1
```

Or manually:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8765
```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

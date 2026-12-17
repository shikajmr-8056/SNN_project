# API & Communication Overview

## WebSocket Protocol (Frontend <-> Backend)

- **Canonical wire specification:** [shared/protocols/websocket/telemetry-protocol.md](../../shared/protocols/websocket/telemetry-protocol.md)
- **Authoritative frontend parser:** [frontend/src/sonar/types.ts](../../frontend/src/sonar/types.ts) (`backendMessage` Zod discriminated union)
- **Live Python backend server:** [backend/app/main.py](../../backend/app/main.py) (`ws://127.0.0.1:8765/ws` and `/`)

### Live WebSocket Message Types

- `telemetry` (~20 Hz) — `level`, `db`, `spectrum` (64 bins), `waveform`, `mics` (1 channel for laptop mic), `peak_hz`, `centroid_hz`
- `detection` (`0.25 s` hop on `2.0 s` window) — `category` (`alarm` | `siren` | `machinery` | `unknown` | `silence`), `display_label`, `confidence`, `scores_calibrated`, `azimuth` (`null` for mono laptop mic -> `"DIRECTION UNAVAILABLE"`), `intensity_db`, `spike_rate`, `machine_type`, `machine_condition` (`normal` | `abnormal` | `unavailable`), `anomaly_score`, `anomaly_threshold`, `alert_active`, `alert_id`, `alert_severity`, `alert_state`, `hardware_connected`, `model_ready`, `secondary_events`, `class_scores`
- `status` — `device`, `channels`, `sample_rate`, `model`, `latency_ms`, `hardware_connected`, `model_ready`, `machine_type`, `supported_machine_types`
- `log` — terminal status/alert line

## Backend REST Endpoints (`http://127.0.0.1:8765`)

- `GET /api/health` — returns backend health, `hardware_connected`, `model_ready`, `supported_machine_types`, `machine_type`, and last error
- `GET /api/devices` — enumerates PortAudio input devices via `sounddevice`
- `GET /api/serial/ports` — enumerates host COM/serial ports and reports Pico decoder status (`"Hardware assembled; Pico integration/testing pending"`)
- `POST /api/serial/connect` & `POST /api/serial/disconnect` — validates selected serial port/baud rate and reports honest port or pending-decoder errors
- `GET /api/config` — returns active `mic_device_id`, `machine_type`, and thresholds
- `POST /api/config` — updates `mic_device_id`, `machine_type` (`none`, `fan`, `pump`), `hop_sec`, `confirm_windows`, `clear_windows`, `silence_db_threshold`, `unknown_confidence_threshold`, or `unknown_margin_threshold`

## Planned Hardware Transport (`shared/protocols/usb/`)

See [shared/protocols/usb/README.md](../../shared/protocols/usb/README.md) and [backend/app/devices/transports/pico_usb.py](../../backend/app/devices/transports/pico_usb.py) for the future 4-channel Pico 2 W USB CDC binary serial pathway (not yet implemented).

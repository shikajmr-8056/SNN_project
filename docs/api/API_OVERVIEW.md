# API & Communication Overview

## WebSocket Protocol (Frontend <-> Backend)

- **Canonical wire specification:** [shared/protocols/websocket/telemetry-protocol.md](../../shared/protocols/websocket/telemetry-protocol.md)
- **Authoritative frontend parser:** [frontend/src/sonar/types.ts](../../frontend/src/sonar/types.ts) (`backendMessage` Zod discriminated union)
- **Minimal example bridge:** [shared/protocols/websocket/sonar_bridge_example.py](../../shared/protocols/websocket/sonar_bridge_example.py)

Current message types supported by the frontend:
- `telemetry` — signal level, dBFS, spectrum, waveform, per-mic levels (`M1..M4`), peak/centroid/SNR metrics
- `detection` — `category` (`alarm`, `siren`, `machinery`, `impact`, `unknown`, `silence`), `confidence`, `azimuth` (degrees clockwise from front, or `null`), `uncertainty`, `loc_confidence`, `intensity_db`, `duration_ms`, `spike_rate`
- `status` — `device`, `model`, `firmware`, `channels`, `sample_rate`, `latency_ms`
- `log` — terminal log line

## Backend REST & Lifecycle Extensions (Planned)

Planned under `backend/app/api/` and `backend/app/alerts/` (not yet implemented):
- Configuration and threshold retrieval/updates
- Historical event log queries (optional SQLite storage)
- Explicit event termination and hardware disconnection state reporting
- See [backend/README.md](../../backend/README.md) and [shared/protocols/usb/README.md](../../shared/protocols/usb/README.md) for USB CDC serial design targets.

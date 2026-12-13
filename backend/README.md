# Backend Service Boundary

## Current Status

- **Implementation status:** **Not yet implemented.** No FastAPI application, pyserial acquisition daemon, alert manager, or live WebSocket server exists in this directory yet.
- **Illustrative WebSocket bridge:** A minimal reference sender (`sonar_bridge_example.py`) imported from the frontend repository is located at [shared/protocols/websocket/sonar_bridge_example.py](../shared/protocols/websocket/sonar_bridge_example.py).

## Planned Architecture

When implemented, the Python backend will consume the consolidated `acoustic_snn` package (`snn/src/acoustic_snn/`) without duplicating SNN or localization algorithms:

```text
backend/
├── app/
│   ├── api/                    # REST endpoints (configuration, history, health)
│   ├── websocket/              # Live detection/telemetry WebSocket server
│   ├── devices/
│   │   ├── transports/         # USB CDC serial (pyserial); optional future Wi-Fi
│   │   ├── protocols/          # Binary frame decoder, sequence & CRC checks
│   │   └── diagnostics/        # Connection state, packet loss, throughput, latency
│   ├── services/               # Multichannel buffering, SNN inference, TDOA localization
│   ├── alerts/                 # Event activation, severity, cooldown, termination
│   ├── schemas/                # Structured message models matching shared/protocols/
│   ├── storage/                # Optional SQLite event history
│   ├── config.py
│   └── main.py
└── tests/
```

## Design Rules

- Primary hardware transport is **USB CDC serial** (`pyserial`), preserving synchronized 4-channel audio prior to localization.
- Real-time frontend updates use **WebSocket** conforming to [shared/protocols/websocket/telemetry-protocol.md](../shared/protocols/websocket/telemetry-protocol.md) and [frontend/src/sonar/types.ts](../frontend/src/sonar/types.ts).
- Hardware disconnection must be surfaced explicitly as disconnected/unknown state — never as confirmation that an alarm stopped.

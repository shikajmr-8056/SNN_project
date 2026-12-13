# System Architecture

## 1. High-Level Pipeline

The system is designed around a split embedded-acquisition / host-processing architecture:

```text
4 x INMP441 Microphones
          |  I2S (shared SCK & WS, dual SD lines)
          v
Raspberry Pi Pico 2 W (RP2350 PIO + DMA)   [Planned / Incomplete]
          |  USB CDC Serial (framed binary packets)
          v
Python Backend (backend/)                   [Planned / Not Implemented]
          |  Multichannel buffer
          +---------------------------+
          |                           |
          v                           v
SNN Classification            Sound Localization
(acoustic_snn)                (acoustic_snn.localization)
          |                           |
          +-------------+-------------+
                        |
                        v
              Event & Alert Manager         [Planned]
                        |  WebSocket (JSON frames)
                        v
          Frontend Web Dashboard (frontend/) [Implemented UI + Simulator]
```

## 2. Implementation Status by Layer

| Layer | Location | Status | Notes |
|---|---|---|---|
| **Frontend UI (SONAR)** | `frontend/` | Implemented & builds | React 19, TanStack Start, Three.js, Vitest (`20` tests pass). Includes built-in simulation source and WebSocket/Web Serial/Web Audio link adapters. |
| **SNN & Localization Core** | `snn/src/acoustic_snn/` | Implemented (offline/unit-tested) | 16 kHz MFCC, Bernoulli rate & latency spike encoding, 2-layer `LIFClassifier`, 2-channel GCC-PHAT and cross-correlation. Model not yet trained. |
| **Dataset Pipeline** | `scripts/dataset/` | Implemented & tested | Safe, idempotent clip slicing + SHA-256 source/clip hashing + 16-col manifest (`319` clips from `5` files / `1` independent source per class). |
| **Backend Bridge / API** | `backend/` | Planned (not implemented) | Illustrative example bridge exists at `shared/protocols/websocket/sonar_bridge_example.py`. |
| **Hardware Firmware** | `hardware/firmware/` | Incomplete | Only 0-byte `pico_blink` placeholder exists; RP2350 PIO/DMA/USB CDC firmware not yet written. |

## 3. Architectural Invariants

1. **Multichannel preservation:** Synchronized 4-channel audio timing must be preserved for TDOA localization before generating any mono mix for SNN classification.
2. **Primary hardware transport:** USB CDC serial (`pyserial`) with binary packet framing; Wi-Fi is not the primary prototype link.
3. **Truthful UI telemetry:** Disconnected hardware must never be presented as connected; simulated events must never be presented as live hardware detections.
4. **Source-independent splits:** Dataset splits must group by `source_hash` / `source_group` to avoid recording leakage.

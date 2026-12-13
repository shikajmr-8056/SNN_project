# Integration Roadmap

1. **Dataset Expansion & Source-Grouped Training (Immediate Priority)**
   - Collect >= 5–10 independent recordings per category (`alarms`, `sirens`, `machinery`, `impacts`) plus a `background` / no-event class.
   - Run `scripts/dataset/prepare_dataset.py` and record `KNOWN_SOURCE_GROUPS` for any related files.
   - Implement a `Dataset`/`DataLoader` splitting strictly by `source_group` / `source_hash` and connect `acoustic_snn.training.train` + `acoustic_snn.evaluation.evaluate`.
   - Save validated checkpoints to `models/checkpoints/`.

2. **Hardware Assembly & RP2350 Firmware**
   - Finalize perfboard geometry, GPIO assignments (SCK, WS, SD0, SD1, L/R), and decoupling capacitors for the Pico 2 W + 4x INMP441 array.
   - Implement C/C++ Pico SDK firmware using PIO + DMA for synchronized 4-channel I2S capture.
   - Finalize binary framing specification in `shared/protocols/usb/` and stream over USB CDC serial.

3. **4-Channel Localization Calibration**
   - Extend `acoustic_snn.localization` from 2-channel (-90° to +90°) TDOA to 4-microphone 360° azimuth estimation using measured microphone coordinates.
   - Align coordinate convention with the frontend (`0° = front`, clockwise from above).

4. **Backend Acquisition, Inference & WebSocket Service (`backend/`)**
   - Implement `pyserial` transport, binary packet decoder, sequence/CRC diagnostics, multichannel ring buffer, live inference + localization service, and alert lifecycle manager.
   - Expose WebSocket telemetry/detection stream matching `shared/protocols/websocket/telemetry-protocol.md` and `frontend/src/sonar/types.ts`.

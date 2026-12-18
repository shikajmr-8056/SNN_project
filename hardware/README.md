# Hardware Workspace — Raspberry Pi Pico 2 W & 4x INMP441 Array

## Current Status

- **Assembly status:** Physical Raspberry Pi Pico 2 W (RP2350) + 4 x INMP441 perfboard array assembled (`8.5 cm` horizontal x `9.5 cm` vertical spacing). Verify `MIC 2` and `MIC 4` `L/R` pins are firmly tied to `GND` (not floating) before first power-up.
- **Firmware status:** **Implemented & Compiled (Pending Physical Flash/Validation).** Built with official Raspberry Pi Pico SDK `2.3.1` (`rp2350-arm-s`, `pico2_w`):
  - Compiled binary: [snn_pico_i2s.uf2](firmware/build/snn_pico_i2s.uf2) (`64,000` bytes)
  - PIO lockstep 4-channel I2S capture (`GP10` SCK, `GP11` WS, `GP12` MIC 1/2, `GP13` MIC 3/4) + ping-pong DMA + SWAR de-interleave + `SNNA` v1 binary USB CDC frames (`16,000 Hz`, 4-ch `int16` PCM, `129.25 KB/s`).
  - Physical hardware capture and USB CDC transmission on the actual board remain pending until the user connects the Pico USB data cable and flashes `snn_pico_i2s.uf2`.

## Firmware Files

```text
hardware/
├── firmware/
│   ├── include/
│   │   ├── pins.h                 # Confirmed GPIO assignments (GP10..GP13) & 8.5 x 9.5 cm coords
│   │   └── protocol.h             # SNNA v1 2068-byte binary frame definition & CRC-16/CCITT
│   ├── src/
│   │   ├── pio/i2s_4ch.pio        # Single-SM synchronized I2S dual-data capture (SCK=GP10, WS=GP11)
│   │   └── main.c                 # Ping-pong DMA + SWAR bit-deinterleave + USB CDC streaming
│   ├── CMakeLists.txt             # Pico SDK 2.3.1 build target (`snn_pico_i2s`)
│   └── build/
│       └── snn_pico_i2s.uf2       # Prebuilt RP2350 UF2 ready to drag-and-drop onto RPI-RP2
```

## Flashing `snn_pico_i2s.uf2` (Manual Hardware Steps)

1. Verify `MIC 2` & `MIC 4` `L/R` pins are tied to `GND`, and `MIC 1` & `MIC 3` `L/R` pins are tied to `3.3V`.
2. Hold **BOOTSEL** on the Raspberry Pi Pico 2 W while plugging a **USB data cable** into your Windows laptop (`RPI-RP2` drive appears).
3. Copy `c:\SNN_project\hardware\firmware\build\snn_pico_i2s.uf2` onto `RPI-RP2` (or run `picotool load -f -x hardware\firmware\build\snn_pico_i2s.uf2`).
4. The Pico reboots as a USB Serial CDC COM port (e.g., `COM5` in Device Manager / SONAR `SCAN`).
5. See [docs/hardware/WIRING_CONFIGURATION.md](../docs/hardware/WIRING_CONFIGURATION.md) and [shared/protocols/usb/README.md](../shared/protocols/usb/README.md).

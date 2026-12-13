# Hardware Workspace — Raspberry Pi Pico 2 W & 4x INMP441 Array

## Current Status

- **Firmware status:** **Incomplete / Not Implemented.** Only the empty placeholder file [pico_blink](firmware/pico_blink) (0 bytes) currently exists. No working C/C++ firmware or PIO I2S capture program has been implemented, compiled, or tested on hardware.
- **Assembly status:** Hardware assembly and passive component selection are in progress. GPIO pin assignments, perfboard dimensions, and microphone coordinates are **not yet confirmed** (see [frontend/src/sonar/hardware.ts](../frontend/src/sonar/hardware.ts) for illustrative UI geometry only).

## Planned Directory Ownership

```text
hardware/
├── firmware/
│   ├── src/
│   │   ├── acquisition/
│   │   ├── i2s/
│   │   ├── pio/
│   │   ├── buffering/
│   │   ├── communication/
│   │   └── diagnostics/
│   ├── include/
│   ├── CMakeLists.txt
│   └── pico_blink        # Existing 0-byte placeholder
├── electronics/
│   ├── schematics/
│   ├── wiring/
│   ├── pcb/
│   └── bom.csv
├── mechanical/
├── calibration/
└── tests/
```

## Target Design Constraints

- **Microcontroller:** Raspberry Pi Pico 2 W (RP2350), C/C++ with Raspberry Pi Pico SDK, PIO, and DMA.
- **Microphones:** Four INMP441 digital I2S MEMS microphones sharing synchronized SCK and WS clocks across two SD data lines (left/right channel selection per pair).
- **Host transport:** USB CDC serial carrying framed binary multichannel audio packets (see [shared/protocols/usb/README.md](../shared/protocols/usb/README.md)). Do not use continuous text-based serial printing for raw multichannel audio or Wi-Fi as the primary prototype transport.

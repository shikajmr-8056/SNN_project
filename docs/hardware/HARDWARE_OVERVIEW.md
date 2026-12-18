# Hardware Overview

## Selected Components

- **Microcontroller:** Raspberry Pi Pico 2 W (RP2350)
- **Microphones:** 4 x INMP441 digital I2S MEMS microphones (`8.5 cm` horizontal x `9.5 cm` vertical spacing)
- **Prototyping / Passives:** Perfboard assembly complete; ensure `0.1 uF` ceramic decoupling capacitors across `VDD`/`GND` near each microphone and verify `MIC 2`/`MIC 4` `L/R` ties to `GND`.

## Current Status

- **Physical assembly:** Perforated board with Pico 2 W + 4 x INMP441 assembled; USB cable flash and live board audio verification are **pending physical connection**.
- **Firmware:** Implemented & compiled (`hardware/firmware/build/snn_pico_i2s.uf2`, `64,000` bytes) using Raspberry Pi Pico SDK `2.3.1`, RP2350 PIO (`i2s_4ch.pio`), ping-pong DMA, SWAR bit-deinterleaving, and binary `SNNA` v1 USB CDC framing (`16,000 Hz`, 4-ch `int16` PCM, `129.25 KB/s`).

## Architecture & Geometry Ownership

- Backend USB decoder & serial transport: [backend/app/devices/protocols/usb_audio.py](../../backend/app/devices/protocols/usb_audio.py) and [backend/app/devices/transports/pico_usb.py](../../backend/app/devices/transports/pico_usb.py)
- Calibrated array coordinates (`8.5 cm x 9.5 cm`): [snn/src/acoustic_snn/utils/config.py](../../snn/src/acoustic_snn/utils/config.py) & [frontend/src/sonar/hardware.ts](../../frontend/src/sonar/hardware.ts)
- Wiring & flashing steps: [WIRING_CONFIGURATION.md](WIRING_CONFIGURATION.md) and [hardware/README.md](../../hardware/README.md)

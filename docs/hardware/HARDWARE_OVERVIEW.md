# Hardware Overview

## Selected Components

- **Microcontroller:** Raspberry Pi Pico 2 W (RP2350)
- **Microphones:** 4 x INMP441 digital I2S MEMS microphones
- **Prototyping / Passives:** Perfboard, connecting wires, 100 kΩ resistors (on hand — verify suitability per pin function), decoupling capacitors (to be acquired per INMP441 datasheet)

## Current Status

- Circuit assembly is **in progress**; four-channel I2S capture has **not yet been implemented, soldered, calibrated, or tested**.
- Only an empty 0-byte firmware placeholder exists at [hardware/firmware/pico_blink](../../hardware/firmware/pico_blink).

## Architecture Constraints

- Operate INMP441 modules from an appropriate **3.3 V** supply with proper decoupling and grounding.
- Share synchronized **SCK** and **WS** clocks across all four microphones; pair two microphones per **SD** data line using opposite **L/R** channel selections.
- Target RP2350 **PIO + DMA** acquisition in C/C++ (Raspberry Pi Pico SDK) streaming framed binary audio over **USB CDC serial** (design target: 4 ch, 16 kHz, 16-bit PCM).
- Illustrative 3D array coordinates used by the frontend live in [frontend/src/sonar/hardware.ts](../../frontend/src/sonar/hardware.ts) and must be updated once physical board measurements are finalized.

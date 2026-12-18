# Hardware Wiring & Array Geometry Configuration

## Microcontroller & Microphones

- **MCU:** Raspberry Pi Pico 2 W (RP2350)
- **Microphones:** 4 x INMP441 digital I2S MEMS microphones (3.3 V supply, `0.1 uF` decoupling capacitor per mic close to `VDD`/`GND`)
- **Host Transport:** USB CDC binary (`SNNA` v1, `16,000 Hz`, 4 channels, `16-bit` PCM, `129.25 KB/s`)

## Confirmed GPIO Pinout (I2S Dual Data Line Mode)

`GP10`/`GP11` are consecutive side-set pins for shared clocks, and `GP12`/`GP13` are consecutive input pins sampled in lockstep by one RP2350 PIO state machine (`src/pio/i2s_4ch.pio`):

| Signal | Pico 2 W Pin / Rail | Connected Microphones & Pins | Notes |
|---|---|---|---|
| **3.3 V** | `3V3(OUT)` | `MIC 1..4 VDD`, `MIC 1 L/R`, `MIC 3 L/R` | Left channel (`WS = 0`) selected for MIC 1 & MIC 3 |
| **GND** | `GND` | `MIC 1..4 GND`, `MIC 2 L/R`, `MIC 4 L/R` | **Verify MIC 2 & MIC 4 L/R are tied firmly to GND (Right channel, `WS = 1`)** |
| **SCK (BCLK)** | `GP10` | `MIC 1..4 SCK` | Shared `1.024 MHz` bit clock (`64 * 16,000 Hz`) |
| **WS (LRCLK)** | `GP11` | `MIC 1..4 WS` | Shared `16.000 kHz` frame clock (`GP10 + 1`) |
| **SD Pair 1/2** | `GP12` | `MIC 1 SD` (Left) + `MIC 2 SD` (Right) | Decoded as Channel 0 (`MIC 1`) and Channel 1 (`MIC 2`) |
| **SD Pair 3/4** | `GP13` | `MIC 3 SD` (Left) + `MIC 4 SD` (Right) | Decoded as Channel 2 (`MIC 3`) and Channel 3 (`MIC 4`) |

> **Important INMP441 L/R Check:** On INMP441 breakout boards, `L/R` does **not** have an internal pull-down resistor on all revisions. Before connecting USB, confirm continuity between `MIC 2 L/R -> GND` and `MIC 4 L/R -> GND`.

## Calibrated Array Geometry & SONAR Orientation (`8.5 cm x 9.5 cm`)

Matches `ARRAY_MIC_COORDS_M` in [config.py](../../snn/src/acoustic_snn/utils/config.py) and `DEFAULT_HARDWARE` in [hardware.ts](../../frontend/src/sonar/hardware.ts):

- **Fixed Board Orientation (`rotationDeg = 0`):** Seen from above with components facing up:
  - **Front (`0 deg` / `"UP"`):** Wi-Fi antenna / wireless shield edge (`+y` / `-z`)
  - **Right (`90 deg`):** GPIO 0..15 header edge (`+x`)
  - **Rear (`180 deg`):** Micro-USB connector edge (`-y` / `+z`)
  - **Left (`270 deg`):** Power/ADC header edge (`-x`)
- **Horizontal spacing:** `8.5 cm` (`+-0.0425 m`)
- **Vertical spacing:** `9.5 cm` (`+-0.0475 m`)

| Channel | Mic Label | I2S Line / Slot | `(x, y)` Coordinates (cm) | Quadrant Facing `0 deg` Front |
|---|---|---|---|---|
| Ch 0 | `MIC 1` | `GP12` Right (`L/R = 3.3V`) | `(-4.25, +4.75)` | Front-Left (`NW`) |
| Ch 1 | `MIC 2` | `GP12` Left (`L/R = GND`) | `(+4.25, +4.75)` | Front-Right (`NE`) |
| Ch 2 | `MIC 3` | `GP13` Right (`L/R = 3.3V`) | `(-4.25, -4.75)` | Rear-Left (`SW`) |
| Ch 3 | `MIC 4` | `GP13` Left (`L/R = GND`) | `(+4.25, -4.75)` | Rear-Right (`SE`) |

> If your perfboard has swapped `MIC 1..4` corners relative to this table, update only `ARRAY_MIC_COORDS_M` in `snn/src/acoustic_snn/utils/config.py` and `hardware.ts` (azimuth accuracy depends directly on matching corner channel indices).

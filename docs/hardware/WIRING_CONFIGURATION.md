# Wiring Configuration

> **Status:** **Pending verification.** Exact GPIO pin allocations, resistor roles, decoupling capacitor placement, and physical array geometry have **not** yet been confirmed against RP2350 PIO/DMA constraints and the official INMP441 datasheet.

## Required Signal Groups (Per INMP441 Datasheet & Pico 2 W Constraints)

| Signal | Direction / Role | Notes |
|---|---|---|
| `VDD` | 3.3 V power | Add local ceramic decoupling capacitors near each INMP441 per datasheet. |
| `GND` | Common ground | Keep ground return paths short and shared across all 4 microphones and Pico 2 W. |
| `SCK` | Bit clock (shared) | Driven by RP2350 PIO; shared across all 4 microphones for sample synchronization. |
| `WS` | Word select / LRCLK (shared) | Driven by RP2350 PIO; shared across all 4 microphones. |
| `SD` | Serial data (2 lines) | Two microphones share one `SD` line via opposite `L/R` tie (`VDD` vs `GND`). |
| `L/R` | Channel select | Tie to `GND` (left) or `VDD` (right) per pair. Verify pull/tie requirements before using 100 kΩ resistors. |

Do not assign GPIO pins arbitrarily before finalizing the RP2350 PIO state-machine layout.

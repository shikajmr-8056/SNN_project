# USB CDC Serial Binary Audio Protocol (Proposed Design Targets)

> **Status:** **Proposed / Unimplemented.** No Pico 2 W firmware or Python binary decoder exists yet. These parameters are design targets to be finalized and validated alongside RP2350 PIO/DMA firmware development.

## Target Parameters

- **Transport:** USB CDC serial (`pyserial` on host)
- **Channels:** 4 synchronized INMP441 microphones (multichannel timing preserved for TDOA localization)
- **Target sample rate:** 16,000 Hz
- **Target sample format:** 16-bit signed PCM transmitted samples
- **Estimated raw payload rate:** ~128,000 bytes/s before packet framing overhead

## Required Packet Elements (To Be Specified Before Implementation)

- Sync header / magic bytes
- Protocol version
- Monotonic packet sequence number (for drop/reordering detection)
- Channel count and channel ordering (`M1..M4`)
- Sample rate and sample format identifier
- Samples per packet and payload byte length
- Endianness (byte order)
- Integrity check (e.g., CRC-16/CRC-32)
- Stream reset / resynchronization behavior on reconnect or buffer overrun

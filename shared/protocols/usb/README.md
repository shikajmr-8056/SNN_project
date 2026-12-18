# USB CDC Serial Binary Audio Protocol (`SNNA` v1)

> **Status:** **Implemented in RP2350 C/C++ firmware (`hardware/firmware/`) and Python host decoder (`backend/app/devices/protocols/usb_audio.py`).** Physical device throughput and live acoustic capture remain pending board connection and physical calibration.

## Link & Audio Parameters

- **Transport:** USB CDC serial (`pyserial` on host; RP2350 Full-Speed USB CDC)
- **Channels:** 4 synchronized INMP441 microphones (`[M1, M2, M3, M4]`)
- **Sample rate:** 16,000 Hz (RP2350 PIO I2S BCLK = 1.024 MHz = `64 × fs`)
- **Sample format:** Signed 16-bit PCM (`int16`, little-endian), downscaled from 24-bit I2S
- **Samples per packet:** `256` frames (`16.0 ms` per packet)
- **Packet wire size:** `2,068 bytes` (`~129,250 bytes/s` total rate)

## Pin & Channel Mapping (RP2350 Pico 2 W)

| Channel | Data GPIO | INMP441 `L/R` Tie | I2S Slot |
|---|---|---|---|
| `M1` | `GP12` (`SD_A`) | `3.3 V` | Right (`WS = 1`) |
| `M2` | `GP12` (`SD_A`) | `GND` | Left (`WS = 0`) |
| `M3` | `GP13` (`SD_B`) | `3.3 V` | Right (`WS = 1`) |
| `M4` | `GP13` (`SD_B`) | `GND` | Left (`WS = 0`) |

Shared clocks: `SCK = GP10`, `WS = GP11`.

## Binary Frame Layout (Little-Endian)

Total packet size: `16 + (channels * frames * 2) + 4` bytes (`2,068 bytes` for 4 ch × 256 frames).

| Offset | Size | Field | Type | Description |
|---|---|---|---|---|
| `0` | `4` | `magic` | `4s` | Sync header `b"SNNA"` (`0x53 0x4E 0x4E 0x41`) |
| `4` | `1` | `version` | `uint8` | Protocol version (`1`) |
| `5` | `1` | `channels` | `uint8` | Number of audio channels (`4`) |
| `6` | `2` | `sample_rate` | `uint16` | Sample rate in Hz (`16000`) |
| `8` | `4` | `seq` | `uint32` | Monotonic sequence number (incremented +1 per packet) |
| `12` | `2` | `frames` | `uint16` | Audio frames per channel (`256`) |
| `14` | `2` | `flags` | `uint16` | Bit 0: interleaved order (`0`); Bit 1: DMA drop; Bits 2..5: clip flags M1..M4 |
| `16` | `2 * ch * frames` | `payload` | `int16[]` | Interleaved `[M1_0, M2_0, M3_0, M4_0, ...]` (`2048` bytes) |
| `16+N` | `2` | `crc16` | `uint16` | CRC-16/CCITT-FALSE (`poly=0x1021, init=0xFFFF`) over `magic..payload` |
| `18+N` | `2` | `hw_status` | `uint16` | Firmware diagnostic bitmask / reserved (`0`) |

## Resynchronization & Error Handling

- On startup or stream corruption, the host parser scans forward byte-by-byte for `b"SNNA"`, checks `version == 1`, `1 <= channels <= 8`, `frames > 0`, and verifies `crc16`.
- Packets failing CRC are rejected (`crc_errors += 1`) and scanning advances by 1 byte past the false magic bytes without accepting corrupted PCM.
- Gaps in `seq` increment `dropped_packets` so packet loss is visible in diagnostics.

#ifndef SNN_PICO_PINS_H
#define SNN_PICO_PINS_H

// Confirmed Raspberry Pi Pico 2 W (RP2350) + 4 x INMP441 Wiring
#define PIN_I2S_SCK       10u  // GP10 -> shared BCLK to all 4 INMP441 SCK pins
#define PIN_I2S_WS        11u  // GP11 -> shared LRCLK to all 4 INMP441 WS pins (consecutive with GP10)
#define PIN_I2S_SD_A      12u  // GP12 -> MIC 1 (ch0, L/R=3.3V, Front-Left) & MIC 2 (ch1, L/R=GND, Front-Right)
#define PIN_I2S_SD_B      13u  // GP13 -> MIC 3 (ch2, L/R=3.3V, Rear-Left)  & MIC 4 (ch3, L/R=GND, Rear-Right)

#ifndef AUDIO_SAMPLE_RATE
#define AUDIO_SAMPLE_RATE 16000u
#endif
#define AUDIO_CHANNELS    4u
#define PACKET_FRAMES     256u  // 16 ms @ 16 kHz (8 ms @ 32 kHz) per SNNA v1 packet

// INMP441 sensitivity is -26 dBFS @ 94 dB SPL (24-bit signed).
// Shift right by 7 (+6 dB headroom boost relative to raw 24->16 >> 8) and saturate cleanly.
#define I2S_SHIFT_BITS    7

#endif

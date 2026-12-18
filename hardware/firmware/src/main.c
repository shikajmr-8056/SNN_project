/**
 * Raspberry Pi Pico 2 W (RP2350) 4-channel synchronized INMP441 I2S -> USB CDC binary streamer.
 *
 * Uses 1 PIO state machine (shared GP10 SCK, GP11 WS, simultaneous GP12+GP13 capture)
 * chained with 2 ping-pong DMA channels to stream CRC-16 protected `SNNA` v1 frames
 * at 16,000 Hz, 4 channels, 16-bit signed PCM.
 */

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "hardware/clocks.h"
#include "hardware/dma.h"
#include "hardware/irq.h"
#include "hardware/pio.h"

#include "pins.h"
#include "protocol.h"
#include "i2s_4ch.pio.h"

// 4 uint32 words per 4-channel audio frame (left_hi, left_lo, right_hi, right_lo)
#define WORDS_PER_FRAME 4u
#define DMA_WORDS_COUNT (PACKET_FRAMES * WORDS_PER_FRAME)

static uint32_t dma_buf_a[DMA_WORDS_COUNT] __attribute__((aligned(4)));
static uint32_t dma_buf_b[DMA_WORDS_COUNT] __attribute__((aligned(4)));

static int dma_chan_a = -1;
static int dma_chan_b = -1;

static volatile uint8_t buf_ready_mask = 0;
static volatile uint32_t dma_drop_count = 0;

static inline uint32_t compact_even_bits16(uint32_t x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4)) & 0x00FF00FFu;
    x = (x | (x >> 8)) & 0x0000FFFFu;
    return x;
}

static inline int16_t i2s_raw_to_pcm16(uint32_t raw, uint16_t *flags, uint16_t clip_bit) {
    // Bit 31 is 1-BCLK Philips I2S delay dummy; bits 30..7 hold the 24-bit signed sample.
    int32_t s24 = ((int32_t)(raw << 1)) >> 8;
    int32_t scaled = s24 >> I2S_SHIFT_BITS;
    if (scaled > 32767) {
        *flags |= clip_bit;
        return 32767;
    }
    if (scaled < -32768) {
        *flags |= clip_bit;
        return -32768;
    }
    return (int16_t)scaled;
}

static void __isr dma_irq_handler(void) {
    uint32_t status = dma_hw->ints0;
    if (status & (1u << dma_chan_a)) {
        dma_hw->ints0 = (1u << dma_chan_a);
        dma_channel_set_write_addr(dma_chan_a, dma_buf_a, false);
        if (buf_ready_mask & 0x01u) {
            dma_drop_count++;
        }
        buf_ready_mask |= 0x01u;
    }
    if (status & (1u << dma_chan_b)) {
        dma_hw->ints0 = (1u << dma_chan_b);
        dma_channel_set_write_addr(dma_chan_b, dma_buf_b, false);
        if (buf_ready_mask & 0x02u) {
            dma_drop_count++;
        }
        buf_ready_mask |= 0x02u;
    }
}

static void init_i2s_pio_and_dma(void) {
    PIO pio = pio0;
    uint offset = pio_add_program(pio, &i2s_4ch_program);
    uint sm = 0;

    pio_gpio_init(pio, PIN_I2S_SCK);
    pio_gpio_init(pio, PIN_I2S_WS);
    pio_gpio_init(pio, PIN_I2S_SD_A);
    pio_gpio_init(pio, PIN_I2S_SD_B);

    gpio_set_pulls(PIN_I2S_SD_A, false, true);
    gpio_set_pulls(PIN_I2S_SD_B, false, true);

    pio_sm_set_consecutive_pindirs(pio, sm, PIN_I2S_SCK, 2, true);   // GP10, GP11 outputs
    pio_sm_set_consecutive_pindirs(pio, sm, PIN_I2S_SD_A, 2, false); // GP12, GP13 inputs

    pio_sm_config c = i2s_4ch_program_get_default_config(offset);
    sm_config_set_sideset_pins(&c, PIN_I2S_SCK);
    sm_config_set_in_pins(&c, PIN_I2S_SD_A);
    sm_config_set_in_shift(&c, false, true, 32); // MSB-first shift left, autopush at 32 bits
    sm_config_set_fifo_join(&c, PIO_FIFO_JOIN_RX);

    // 128 PIO clock cycles per stereo frame at 16,000 Hz = 2.048 MHz PIO clock
    float div = (float)clock_get_hz(clk_sys) / (128.0f * (float)AUDIO_SAMPLE_RATE);
    sm_config_set_clkdiv(&c, div);

    pio_sm_init(pio, sm, offset, &c);
    pio_sm_clear_fifos(pio, sm);

    dma_chan_a = dma_claim_unused_channel(true);
    dma_chan_b = dma_claim_unused_channel(true);

    dma_channel_config cfg_a = dma_channel_get_default_config(dma_chan_a);
    channel_config_set_transfer_data_size(&cfg_a, DMA_SIZE_32);
    channel_config_set_read_increment(&cfg_a, false);
    channel_config_set_write_increment(&cfg_a, true);
    channel_config_set_dreq(&cfg_a, pio_get_dreq(pio, sm, false));
    channel_config_set_chain_to(&cfg_a, dma_chan_b);
    dma_channel_configure(dma_chan_a, &cfg_a, dma_buf_a, &pio->rxf[sm], DMA_WORDS_COUNT, false);

    dma_channel_config cfg_b = dma_channel_get_default_config(dma_chan_b);
    channel_config_set_transfer_data_size(&cfg_b, DMA_SIZE_32);
    channel_config_set_read_increment(&cfg_b, false);
    channel_config_set_write_increment(&cfg_b, true);
    channel_config_set_dreq(&cfg_b, pio_get_dreq(pio, sm, false));
    channel_config_set_chain_to(&cfg_b, dma_chan_a);
    dma_channel_configure(dma_chan_b, &cfg_b, dma_buf_b, &pio->rxf[sm], DMA_WORDS_COUNT, false);

    dma_channel_set_irq0_enabled(dma_chan_a, true);
    dma_channel_set_irq0_enabled(dma_chan_b, true);
    irq_set_exclusive_handler(DMA_IRQ_0, dma_irq_handler);
    irq_set_enabled(DMA_IRQ_0, true);

    dma_channel_start(dma_chan_a);
    pio_sm_set_enabled(pio, sm, true);
}

static void send_usb_packet(const uint32_t *raw_words, uint32_t seq, bool had_drop) {
    static snna_packet_t pkt;

    pkt.hdr.magic[0] = SNNA_MAGIC_0;
    pkt.hdr.magic[1] = SNNA_MAGIC_1;
    pkt.hdr.magic[2] = SNNA_MAGIC_2;
    pkt.hdr.magic[3] = SNNA_MAGIC_3;
    pkt.hdr.version = SNNA_VERSION;
    pkt.hdr.channels = AUDIO_CHANNELS;
    pkt.hdr.sample_rate = AUDIO_SAMPLE_RATE;
    pkt.hdr.seq = seq;
    pkt.hdr.frames = PACKET_FRAMES;

    uint16_t flags = had_drop ? SNNA_FLAG_DMA_DROP : 0u;

    for (uint32_t i = 0; i < PACKET_FRAMES; ++i) {
        const uint32_t l_hi = raw_words[i * 4u + 0u];
        const uint32_t l_lo = raw_words[i * 4u + 1u];
        const uint32_t r_hi = raw_words[i * 4u + 2u];
        const uint32_t r_lo = raw_words[i * 4u + 3u];

        // Even bits = GP12 (M1 Right, M2 Left); Odd bits = GP13 (M3 Right, M4 Left)
        const uint32_t left_a  = (compact_even_bits16(l_hi) << 16) | compact_even_bits16(l_lo);
        const uint32_t left_b  = (compact_even_bits16(l_hi >> 1) << 16) | compact_even_bits16(l_lo >> 1);
        const uint32_t right_a = (compact_even_bits16(r_hi) << 16) | compact_even_bits16(r_lo);
        const uint32_t right_b = (compact_even_bits16(r_hi >> 1) << 16) | compact_even_bits16(r_lo >> 1);

        int16_t *dst = &pkt.pcm[i * AUDIO_CHANNELS];
        dst[0] = i2s_raw_to_pcm16(right_a, &flags, SNNA_FLAG_CLIP_M1); // M1: GP12 Right (L/R=3.3V)
        dst[1] = i2s_raw_to_pcm16(left_a,  &flags, SNNA_FLAG_CLIP_M2); // M2: GP12 Left  (L/R=GND)
        dst[2] = i2s_raw_to_pcm16(right_b, &flags, SNNA_FLAG_CLIP_M3); // M3: GP13 Right (L/R=3.3V)
        dst[3] = i2s_raw_to_pcm16(left_b,  &flags, SNNA_FLAG_CLIP_M4); // M4: GP13 Left  (L/R=GND)
    }

    pkt.hdr.flags = flags;
    const size_t crc_len = sizeof(snna_header_t) + sizeof(pkt.pcm);
    pkt.trl.crc16 = snna_crc16_ccitt((const uint8_t *)&pkt, crc_len);
    pkt.trl.hw_status = flags;

    if (!stdio_usb_connected()) {
        return;
    }

    // Write full SNNA v1 packet safely through pico_stdio_usb (mutex-protected, CRLF translation disabled).
    fwrite(&pkt, 1, sizeof(snna_packet_t), stdout);
    fflush(stdout);
}

int main(void) {
    stdio_init_all();
    stdio_set_translate_crlf(&stdio_usb, false);
    setvbuf(stdout, NULL, _IONBF, 0);

    init_i2s_pio_and_dma();

    uint32_t seq = 0;
    uint32_t last_drops = 0;

    while (true) {
        if (buf_ready_mask & 0x01u) {
            uint32_t drops_now = dma_drop_count;
            bool had_drop = (drops_now != last_drops);
            last_drops = drops_now;
            buf_ready_mask &= (uint8_t)~0x01u;
            send_usb_packet(dma_buf_a, seq++, had_drop);
        }
        if (buf_ready_mask & 0x02u) {
            uint32_t drops_now = dma_drop_count;
            bool had_drop = (drops_now != last_drops);
            last_drops = drops_now;
            buf_ready_mask &= (uint8_t)~0x02u;
            send_usb_packet(dma_buf_b, seq++, had_drop);
        }
        tight_loop_contents();
    }
}

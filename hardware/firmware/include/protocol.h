#ifndef SNN_USB_PROTOCOL_H
#define SNN_USB_PROTOCOL_H

#include <stdint.h>
#include <stddef.h>
#include "pins.h"

#define SNNA_MAGIC_0 'S'
#define SNNA_MAGIC_1 'N'
#define SNNA_MAGIC_2 'N'
#define SNNA_MAGIC_3 'A'
#define SNNA_VERSION 1u

#define SNNA_FLAG_DMA_DROP    (1u << 1)
#define SNNA_FLAG_CLIP_M1     (1u << 2)
#define SNNA_FLAG_CLIP_M2     (1u << 3)
#define SNNA_FLAG_CLIP_M3     (1u << 4)
#define SNNA_FLAG_CLIP_M4     (1u << 5)

typedef struct __attribute__((packed)) {
    uint8_t  magic[4];
    uint8_t  version;
    uint8_t  channels;
    uint16_t sample_rate;
    uint32_t seq;
    uint16_t frames;
    uint16_t flags;
} snna_header_t;

typedef struct __attribute__((packed)) {
    uint16_t crc16;
    uint16_t hw_status;
} snna_trailer_t;

typedef struct __attribute__((packed)) {
    snna_header_t  hdr;
    int16_t        pcm[PACKET_FRAMES * AUDIO_CHANNELS];
    snna_trailer_t trl;
} snna_packet_t;

static inline uint16_t snna_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (uint8_t b = 0; b < 8; ++b) {
            if (crc & 0x8000u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

#endif

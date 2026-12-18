"""Streaming parser and diagnostics for Pico 2 W USB CDC `SNNA` v1 binary audio frames."""

from dataclasses import dataclass
import struct
import numpy as np


MAGIC = b"SNNA"
PROTOCOL_VERSION = 1
HEADER_FMT = "<4sBBHIHH"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 16 bytes
TRAILER_FMT = "<HH"
TRAILER_SIZE = struct.calcsize(TRAILER_FMT)  # 4 bytes
MAX_FRAMES_PER_PACKET = 2048
MAX_CHANNELS = 8


def _build_crc16_table() -> tuple[int, ...]:
    tbl: list[int] = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
        tbl.append(crc)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes | bytearray | memoryview, init: int = 0xFFFF) -> int:
    """Compute CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) via lookup table."""
    crc = init & 0xFFFF
    table = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ b) & 0xFF]
    return crc


def encode_snna_packet(
    pcm_int16: np.ndarray,
    *,
    seq: int = 0,
    sample_rate: int = 16000,
    flags: int = 0,
    hw_status: int = 0,
) -> bytes:
    """Encode an `(frames, channels)` int16 array into a valid `SNNA` v1 binary packet."""
    arr = np.asarray(pcm_int16, dtype="<i2")
    if arr.ndim != 2:
        raise ValueError("pcm_int16 must have shape (frames, channels)")
    frames, channels = arr.shape
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        PROTOCOL_VERSION,
        channels,
        int(sample_rate),
        int(seq) & 0xFFFFFFFF,
        int(frames),
        int(flags) & 0xFFFF,
    )
    payload = arr.tobytes(order="C")
    crc = crc16_ccitt(header + payload)
    trailer = struct.pack(TRAILER_FMT, crc, int(hw_status) & 0xFFFF)
    return header + payload + trailer


@dataclass
class DecodedPacket:
    seq: int
    channels: int
    sample_rate: int
    frames: int
    flags: int
    hw_status: int
    audio: np.ndarray  # float32 shape (frames, channels) in [-1.0, 1.0]


class UsbAudioStreamDecoder:
    """
    Incremental byte-stream decoder for `SNNA` v1 USB CDC binary audio packets.
    Handles arbitrary USB chunk boundaries, corrupted headers, CRC mismatches, and packet loss.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.packets_ok = 0
        self.bytes_ok = 0
        self.crc_errors = 0
        self.sync_losses = 0
        self.dropped_packets = 0
        self.last_seq: int | None = None
        self.last_flags: int = 0

    def reset(self) -> None:
        self._buf.clear()
        self.last_seq = None

    def feed(self, chunk: bytes) -> list[DecodedPacket]:
        if chunk:
            self._buf.extend(chunk)

        decoded: list[DecodedPacket] = []
        while len(self._buf) >= HEADER_SIZE + TRAILER_SIZE:
            idx = self._buf.find(MAGIC)
            if idx < 0:
                # Keep at most 3 trailing bytes in case MAGIC spans reads
                drop = max(0, len(self._buf) - 3)
                if drop:
                    self.sync_losses += 1
                    del self._buf[:drop]
                break
            if idx > 0:
                self.sync_losses += 1
                del self._buf[:idx]
                if len(self._buf) < HEADER_SIZE + TRAILER_SIZE:
                    break

            _, ver, ch, sr, seq, frames, flags = struct.unpack_from(HEADER_FMT, self._buf, 0)
            if (
                ver != PROTOCOL_VERSION
                or ch < 1
                or ch > MAX_CHANNELS
                or sr < 8000
                or frames < 1
                or frames > MAX_FRAMES_PER_PACKET
            ):
                self.sync_losses += 1
                del self._buf[:1]
                continue

            payload_bytes = ch * frames * 2
            total_len = HEADER_SIZE + payload_bytes + TRAILER_SIZE
            if len(self._buf) < total_len:
                break  # Wait for remaining bytes of this packet

            crc_expected, hw_status = struct.unpack_from(TRAILER_FMT, self._buf, HEADER_SIZE + payload_bytes)
            crc_actual = crc16_ccitt(self._buf[: HEADER_SIZE + payload_bytes])
            if crc_actual != crc_expected:
                self.crc_errors += 1
                del self._buf[:1]
                continue

            raw_payload = bytes(self._buf[HEADER_SIZE : HEADER_SIZE + payload_bytes])
            del self._buf[:total_len]
            pcm = np.frombuffer(raw_payload, dtype="<i2").reshape(frames, ch)
            audio_f32 = (pcm.astype(np.float32) / 32768.0).clip(-1.0, 1.0)

            if self.last_seq is not None:
                expected_seq = (self.last_seq + 1) & 0xFFFFFFFF
                if seq != expected_seq:
                    gap = (seq - expected_seq) & 0xFFFFFFFF
                    if gap < 10000:
                        self.dropped_packets += gap
            self.last_seq = seq
            self.last_flags = flags
            self.packets_ok += 1
            self.bytes_ok += total_len

            decoded.append(
                DecodedPacket(
                    seq=seq,
                    channels=ch,
                    sample_rate=sr,
                    frames=frames,
                    flags=flags,
                    hw_status=hw_status,
                    audio=audio_f32,
                )
            )

        return decoded

"""Tests for Pico USB CDC SNNA binary decoder, SWAR deinterleave, and 4-ch live SNN+localization pipeline."""

import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.inference.predictor import EventPredictor  # noqa: E402
from acoustic_snn.utils.config import ARRAY_MIC_COORDS_M, SAMPLE_RATE, SPEED_OF_SOUND  # noqa: E402
from backend.app.config import BackendConfig  # noqa: E402
from backend.app.devices.protocols.usb_audio import (  # noqa: E402
    HEADER_SIZE,
    TRAILER_SIZE,
    UsbAudioStreamDecoder,
    encode_snna_packet,
)
from backend.app.devices.transports.pico_usb import PicoUsbCdcTransport, SerialPortInfo  # noqa: E402
from backend.app.services.monitor import AcousticMonitorService  # noqa: E402

SAMPLES_PER_PACKET = 256
FRAME_BYTES = HEADER_SIZE + SAMPLES_PER_PACKET * 4 * 2 + TRAILER_SIZE


def _compact_even_bits16(x: int) -> int:
    """Python reference for the RP2350 SWAR compact_even_bits16 routine in src/main.c."""
    x &= 0x55555555
    x = (x | (x >> 1)) & 0x33333333
    x = (x | (x >> 2)) & 0x0F0F0F0F
    x = (x | (x >> 4)) & 0x00FF00FF
    x = (x | (x >> 8)) & 0x0000FFFF
    return x


class _FakeSerialStream:
    """In-memory pyserial-compatible stream serving framed SNNA packets."""

    def __init__(self, payload: bytes):
        self._buf = payload
        self._pos = 0
        self.is_open = True
        self.in_waiting = len(payload)

    def read(self, size: int) -> bytes:
        if not self.is_open or self._pos >= len(self._buf):
            return b""
        take = max(1, min(size, len(self._buf) - self._pos))
        chunk = self._buf[self._pos : self._pos + take]
        self._pos += take
        self.in_waiting = len(self._buf) - self._pos
        return chunk

    def close(self) -> None:
        self.is_open = False


class PicoUsbPipelineTests(unittest.TestCase):
    def test_swar_bit_deinterleave_matches_dual_line_pio(self):
        # Simulate PIO 32-bit shift output carrying 16 pairs of (bit0=SD12, bit1=SD13)
        sd12_expected = 0xA53C
        sd13_expected = 0x5A91
        interleaved = 0
        for b in range(15, -1, -1):
            b0 = (sd12_expected >> b) & 1
            b1 = (sd13_expected >> b) & 1
            interleaved = (interleaved << 2) | (b1 << 1) | b0

        self.assertEqual(_compact_even_bits16(interleaved), sd12_expected)
        self.assertEqual(_compact_even_bits16(interleaved >> 1), sd13_expected)

    def test_usb_decoder_resync_crc_and_sequence_tracking(self):
        rng = np.random.default_rng(7)
        pcm0 = rng.integers(-8000, 8000, size=(SAMPLES_PER_PACKET, 4), dtype=np.int16)
        pcm2 = rng.integers(-8000, 8000, size=(SAMPLES_PER_PACKET, 4), dtype=np.int16)

        pkt0 = encode_snna_packet(pcm0, seq=0, hw_status=0x01)
        pkt1_bad = bytearray(encode_snna_packet(pcm0, seq=1))
        pkt1_bad[24] ^= 0xFF  # Corrupt payload byte -> CRC mismatch
        pkt2 = encode_snna_packet(pcm2, seq=2, hw_status=0x03)

        # Prepend garbage bytes to test SNNA resynchronization
        wire = b"\x00\xffNOISE_JUNK" + pkt0 + bytes(pkt1_bad) + pkt2
        self.assertEqual(len(pkt0), FRAME_BYTES)

        dec = UsbAudioStreamDecoder()
        packets = []
        # Feed irregular chunk sizes like USB CDC transfers
        for off in range(0, len(wire), 97):
            packets.extend(dec.feed(wire[off : off + 97]))

        self.assertEqual(len(packets), 2)
        self.assertEqual(packets[0].seq, 0)
        self.assertTrue(np.allclose(packets[0].audio, pcm0.astype(np.float32) / 32768.0, atol=1e-5))
        self.assertEqual(packets[1].seq, 2)
        self.assertTrue(np.allclose(packets[1].audio, pcm2.astype(np.float32) / 32768.0, atol=1e-5))
        self.assertEqual(dec.packets_ok, 2)
        self.assertEqual(dec.crc_errors, 1)
        self.assertGreaterEqual(dec.sync_losses, 1)
        self.assertGreaterEqual(dec.dropped_packets, 1)

    def test_pico_usb_4ch_to_monitor_direction_and_snn(self):
        # Synthesize 2.0 s broadband signal from true azimuth 60 deg (Front-Right) on 8.5x9.5 cm array
        rng = np.random.default_rng(123)
        n_total = SAMPLE_RATE * 2
        true_az = 60.0
        rad = np.deg2rad(true_az)
        u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
        coords = np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64)
        taus = (coords @ u) / SPEED_OF_SOUND

        freqs = np.fft.rfftfreq(n_total, d=1.0 / SAMPLE_RATE)
        base = rng.normal(0.0, 0.25, size=n_total).astype(np.float32)
        base_fft = np.fft.rfft(base)
        mc = np.stack(
            [np.fft.irfft(base_fft * np.exp(1j * 2.0 * np.pi * freqs * tau), n=n_total) for tau in taus],
            axis=1,
        )
        # Scale nicely within int16
        mc = np.clip(mc, -0.9, 0.9)
        pcm = (mc * 32767.0).astype(np.int16)

        stream_bytes = bytearray()
        seq = 0
        for off in range(0, n_total - SAMPLES_PER_PACKET + 1, SAMPLES_PER_PACKET):
            stream_bytes.extend(encode_snna_packet(pcm[off : off + SAMPLES_PER_PACKET], seq=seq))
            seq += 1

        fake_ser = _FakeSerialStream(bytes(stream_bytes))
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_pico_pipe_"))
        try:
            pred = EventPredictor(tmp / "no_evt", tmp / "no_mach")
            tr = PicoUsbCdcTransport(
                port="COM9",
                baudrate=921600,
                serial_factory=lambda *a, **kw: fake_ser,
                no_data_timeout_sec=5.0,
            )
            svc = AcousticMonitorService(BackendConfig(), predictor=pred, transport=tr)
            with patch(
                "backend.app.devices.transports.pico_usb.list_serial_ports",
                return_value=[SerialPortInfo(port="COM9", description="Pico USB")],
            ):
                ok, _ = svc.start_capture()
            self.assertTrue(ok)

            # Wait briefly for reader thread to ingest all 125 frames (~32000 samples)
            import time
            deadline = time.monotonic() + 2.0
            while svc._mc_samples < SAMPLE_RATE and time.monotonic() < deadline:
                time.sleep(0.02)

            self.assertGreaterEqual(svc._mc_samples, SAMPLE_RATE)
            telem = svc._compute_telemetry()
            self.assertIsNotNone(telem)
            self.assertEqual(len(telem["mics"]), 4)
            det, _ = svc.run_single_inference()
            self.assertIsNotNone(det["azimuth"])
            err = abs((float(det["azimuth"]) - true_az + 180.0) % 360.0 - 180.0)
            self.assertLess(err, 6.0)
            self.assertIsNotNone(det["loc_confidence"])
            self.assertGreater(det["loc_confidence"], 0.25)

            status = svc.build_status_message()
            self.assertEqual(status["channels"], 4)
            self.assertEqual(status["usb_diagnostics"]["packets_ok"], 125)
            svc.stop_capture()
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_telemetry_highpass_blocks_1hz_drift_and_supports_32khz_resample(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_32k_test_"))
        try:
            pred = EventPredictor(tmp / "no_evt", tmp / "no_mach")
            sr_native = 32000
            n_total = sr_native * 2
            true_az = 270.0
            rad = np.deg2rad(true_az)
            u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
            taus = (np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64) @ u) / SPEED_OF_SOUND

            t = np.arange(n_total, dtype=np.float64) / sr_native
            sig = 0.04 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.02 * np.random.default_rng(5).normal(size=n_total)
            spec = np.fft.rfft(sig)
            freqs = np.fft.rfftfreq(n_total, d=1.0 / sr_native)
            mc = np.stack(
                [np.fft.irfft(spec * np.exp(1j * 2.0 * np.pi * freqs * tau), n=n_total) for tau in taus],
                axis=1,
            )
            # Inject strong 1.2 Hz subsonic drift into MIC 4 (similar to COM13 field capture)
            mc[:, 3] += 0.12 * np.sin(2.0 * np.pi * 1.2 * t)
            pcm = (np.clip(mc, -0.9, 0.9) * 32767.0).astype(np.int16)

            stream_bytes = bytearray()
            for seq, off in enumerate(range(0, n_total - SAMPLES_PER_PACKET + 1, SAMPLES_PER_PACKET)):
                stream_bytes.extend(encode_snna_packet(pcm[off : off + SAMPLES_PER_PACKET], seq=seq, sample_rate=sr_native))

            fake_ser = _FakeSerialStream(bytes(stream_bytes))
            tr = PicoUsbCdcTransport(
                port="COM13",
                baudrate=921600,
                serial_factory=lambda *a, **kw: fake_ser,
                no_data_timeout_sec=5.0,
            )
            svc = AcousticMonitorService(BackendConfig(), predictor=pred, transport=tr)
            with patch(
                "backend.app.devices.transports.pico_usb.list_serial_ports",
                return_value=[SerialPortInfo(port="COM13", description="Pico USB")],
            ):
                ok, _ = svc.start_capture()
            self.assertTrue(ok)

            import time
            deadline = time.monotonic() + 2.0
            while svc._mc_samples < sr_native and time.monotonic() < deadline:
                time.sleep(0.02)

            telem = svc._compute_telemetry()
            self.assertIsNotNone(telem)
            # Peak Hz must detect the 1000 Hz tone, NOT 15.6 Hz Bin-1 drift
            self.assertGreater(telem["peak_hz"], 850.0)
            self.assertLess(telem["peak_hz"], 1150.0)
            # All 4 mics levels must be balanced after 80 Hz HPF
            self.assertLess(telem["mics"][3] - telem["mics"][0], 0.15)
            # Mono SNN ring was cleanly decimated to 16 kHz (~32000 samples over 2 s)
            self.assertGreaterEqual(len(svc._ring), SAMPLE_RATE)

            det, _ = svc.run_single_inference()
            self.assertIsNotNone(det["azimuth"])
            err = abs((float(det["azimuth"]) - true_az + 180.0) % 360.0 - 180.0)
            self.assertLess(err, 5.0)
            svc.stop_capture()
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for calibrated 4-mic 360-degree SRP-PHAT localization (8.5 cm x 9.5 cm INMP441 array)."""

import pathlib
import sys
import unittest
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "snn" / "src"))

from acoustic_snn.localization import ArrayLocalizer360, localize_multiple_sources  # noqa: E402
from acoustic_snn.utils.config import ARRAY_MIC_COORDS_M, SAMPLE_RATE, SPEED_OF_SOUND  # noqa: E402


def _synthesize_far_field_4ch(azimuth_deg: float, duration_sec: float = 0.75, sr: int = SAMPLE_RATE) -> np.ndarray:
    rng = np.random.default_rng(100 + int(azimuth_deg))
    n = int(duration_sec * sr)
    rad = np.deg2rad(azimuth_deg)
    u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
    coords = np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64)
    taus = (coords @ u) / SPEED_OF_SOUND

    # Mix alarm harmonics + broadband texture for realistic GCC-PHAT spectrum
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.25 * rng.normal(size=n) + 0.2 * np.sin(2 * np.pi * 1200 * t) + 0.15 * np.sin(2 * np.pi * 2400 * t)
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mc = np.stack([np.fft.irfft(spec * np.exp(1j * 2.0 * np.pi * freqs * tau), n=n) for tau in taus], axis=1)
    return mc.astype(np.float32)


def _synthesize_near_field_4ch(source_xy: tuple[float, float], duration_sec: float = 0.75, sr: int = SAMPLE_RATE) -> np.ndarray:
    rng = np.random.default_rng(77)
    n = int(duration_sec * sr)
    sx, sy = source_xy
    coords = np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64)
    dists = np.sqrt((coords[:, 0] - sx) ** 2 + (coords[:, 1] - sy) ** 2)
    taus = -(dists - np.min(dists)) / SPEED_OF_SOUND  # positive lag relative to closest mic -> negative advance? Check: x(t - tau) where tau = (d - d_min)/c
    # Closer mic arrives earlier -> further mic delayed by +((d - d_min)/c)
    lags = (dists - np.min(dists)) / SPEED_OF_SOUND

    t = np.arange(n, dtype=np.float64) / sr
    # Simulated sweep siren + broadband phone speaker harmonic texture
    sig = 0.2 * rng.normal(size=n) + 0.25 * np.sin(2 * np.pi * (800.0 + 300.0 * np.sin(2 * np.pi * 1.5 * t)) * t)
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mc = np.stack([np.fft.irfft(spec * np.exp(-1j * 2.0 * np.pi * freqs * lag), n=n) for lag in lags], axis=1)
    return mc.astype(np.float32)


class TestArrayLocalizer360(unittest.TestCase):
    def test_360_degree_azimuth_accuracy_on_calibrated_geometry(self):
        loc = ArrayLocalizer360()
        for true_az in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            mc = _synthesize_far_field_4ch(true_az)
            est = loc.localize(mc, SAMPLE_RATE)
            self.assertIsNotNone(est.azimuth_deg, msg=f"Failed to localize {true_az} deg")
            err = abs((float(est.azimuth_deg) - true_az + 180.0) % 360.0 - 180.0)
            self.assertLess(err, 4.0, msg=f"true={true_az}, est={est.azimuth_deg}, err={err}")
            self.assertGreater(est.confidence, 0.28)

    def test_near_field_left_source_and_subsonic_drift_rejection(self):
        # Simulate phone 12 cm from Left midpoint (-0.1625 m, 0.0 m) + heavy 1 Hz DC wander on MIC 4
        mc = _synthesize_near_field_4ch((-0.1625, 0.0))
        t = np.arange(mc.shape[0], dtype=np.float32) / SAMPLE_RATE
        mc[:, 3] += 0.09 * np.sin(2.0 * np.pi * 1.2 * t) + 0.02  # Massive subsonic drift on MIC 4
        est = ArrayLocalizer360().localize(mc, SAMPLE_RATE)
        self.assertIsNotNone(est.azimuth_deg)
        err = abs((float(est.azimuth_deg) - 270.0 + 180.0) % 360.0 - 180.0)
        self.assertLess(err, 6.0, msg=f"near-field est={est.azimuth_deg}, range={est.steered_range_m}")
        # After 220-6800 Hz bandpass, MIC 4 RMS must match other mics rather than blowing up 6x
        self.assertLess(est.channel_rms[3] / max(est.channel_rms[0], 1e-6), 1.6)

    def test_uncorrelated_noise_is_not_assigned_fake_confident_direction(self):
        rng = np.random.default_rng(999)
        mc_diffuse = rng.normal(0.0, 0.1, size=(SAMPLE_RATE, 4)).astype(np.float32)
        loc = ArrayLocalizer360()
        est = loc.localize(mc_diffuse, SAMPLE_RATE)
        # Either rejected as None or low confidence
        if est.azimuth_deg is not None:
            self.assertLess(est.confidence, 0.25)

    def test_localize_multiple_sources_wrapper_returns_azimuth(self):
        mc = _synthesize_far_field_4ch(90.0)
        est = localize_multiple_sources(mc, SAMPLE_RATE)
        self.assertIsNotNone(est.azimuth_deg)
        self.assertLess(abs((float(est.azimuth_deg) - 90.0 + 180.0) % 360.0 - 180.0), 4.0)


if __name__ == "__main__":
    unittest.main()

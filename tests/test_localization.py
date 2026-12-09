# tests/test_localization.py
# Unit tests for the localization algorithms.
# Run from the project root:
#   python -m pytest tests/test_localization.py -v

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from localization.cross_correlation import compute_delay, delay_to_angle as cc_angle
from localization.gcc_phat import gcc_phat, delay_to_angle as gcc_angle


SR = 22050  # sample rate used in all tests


class TestCrossCorrelation(unittest.TestCase):

    def test_zero_delay_identical_signals(self):
        """Identical signals must produce zero (or near-zero) delay."""
        t = np.linspace(0, 1, SR)
        sig = np.sin(2 * np.pi * 440 * t)
        delay_sec, _ = compute_delay(sig, sig, SR)
        self.assertAlmostEqual(delay_sec, 0.0, places=2)

    def test_known_delay(self):
        """A signal delayed by D samples must be detected as ≈ D/SR seconds."""
        rng = np.random.default_rng(0)
        sig = rng.standard_normal(SR)
        D = 20   # samples
        delayed = np.pad(sig, (D, 0))[:SR]
        delay_sec, delay_samp = compute_delay(sig, delayed, SR)
        self.assertEqual(delay_samp, -D)

    def test_angle_centre(self):
        """Zero delay → angle should be 0 degrees."""
        self.assertAlmostEqual(cc_angle(0.0), 0.0, places=5)


class TestGCCPHAT(unittest.TestCase):

    def test_zero_delay_identical_signals(self):
        """Identical signals must produce near-zero delay with GCC-PHAT."""
        t = np.linspace(0, 1, SR)
        sig = np.sin(2 * np.pi * 440 * t)
        delay_sec, _ = gcc_phat(sig, sig, SR)
        self.assertAlmostEqual(delay_sec, 0.0, places=2)

    def test_angle_centre(self):
        """Zero delay → angle should be 0 degrees."""
        self.assertAlmostEqual(gcc_angle(0.0), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()

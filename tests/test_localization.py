# test_localization.py
# Purpose: Unit tests for sound localization algorithms (cross-correlation, GCC-PHAT).

import unittest
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from localization.cross_correlation import compute_time_delay, estimate_direction_from_delay
from localization.gcc_phat import gcc_phat, estimate_direction_gcc_phat


class TestCrossCorrelation(unittest.TestCase):
    """Test cases for time delay estimation using cross-correlation."""

    def test_zero_delay(self):
        """Test that identical signals have zero delay."""
        signal = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 22050))
        delay_sec, delay_samp = compute_time_delay(signal, signal, sample_rate=22050)
        self.assertAlmostEqual(delay_sec, 0.0, places=3)

    def test_known_delay(self):
        """Test a signal with a known delay."""
        # TODO: Create signals with artificial time delay and verify detection
        pass


class TestGCCPHAT(unittest.TestCase):
    """Test cases for GCC-PHAT localization."""

    def test_gcc_phat_zero_delay(self):
        """Test GCC-PHAT with identical signals."""
        signal = np.sin(2 * np.pi * 440 * np.linspace(0, 1, 22050))
        delay_sec, delay_samp = gcc_phat(signal, signal, sample_rate=22050)
        self.assertAlmostEqual(delay_sec, 0.0, places=2)


if __name__ == "__main__":
    unittest.main()

# tests/test_audio.py
# Unit tests for audio loading and processing utilities.
# Run from the project root:
#   python -m pytest tests/test_audio.py -v

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import numpy as np

from audio.processing import pad_or_trim, segment_audio, bandpass_filter


class TestPadOrTrim(unittest.TestCase):

    def test_pads_short_signal(self):
        sig = np.ones(100)
        out = pad_or_trim(sig, 200)
        self.assertEqual(len(out), 200)
        np.testing.assert_array_equal(out[100:], 0)

    def test_trims_long_signal(self):
        sig = np.ones(300)
        out = pad_or_trim(sig, 200)
        self.assertEqual(len(out), 200)

    def test_exact_length_unchanged(self):
        sig = np.ones(200)
        out = pad_or_trim(sig, 200)
        self.assertEqual(len(out), 200)


class TestSegmentAudio(unittest.TestCase):

    def test_segment_count(self):
        """A 4-second signal with 1 s windows and 0.5 s hop gives 7 segments."""
        sr  = 1000
        sig = np.zeros(4 * sr)
        segs = segment_audio(sig, sr, window_sec=1.0, hop_sec=0.5)
        self.assertEqual(len(segs), 7)

    def test_segment_length(self):
        sr  = 1000
        sig = np.zeros(5 * sr)
        segs = segment_audio(sig, sr, window_sec=1.0, hop_sec=1.0)
        for s in segs:
            self.assertEqual(len(s), sr)


class TestBandpassFilter(unittest.TestCase):

    def test_output_length(self):
        """Filtered signal should have the same length as the input."""
        rng = np.random.default_rng(0)
        sig = rng.standard_normal(4410)
        filtered = bandpass_filter(sig, sample_rate=22050, lowcut=300, highcut=3000)
        self.assertEqual(len(filtered), len(sig))


if __name__ == "__main__":
    unittest.main()

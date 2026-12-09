# test_snn.py
# Purpose: Unit tests for SNN components (spike encoding, LIF model, training).

import unittest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from snn.spike_encoding import rate_encode, latency_encode
from snn.lif_model import LIFClassifier, count_spikes


class TestSpikeEncoding(unittest.TestCase):
    """Test cases for spike encoding methods."""

    def test_rate_encode_shape(self):
        """Test that rate encoding produces correct output shape."""
        features = np.random.rand(13, 10)  # 13 MFCCs, 10 time steps
        spikes = rate_encode(features, num_steps=50)
        self.assertEqual(spikes.shape, (50, 13, 10))

    def test_latency_encode_shape(self):
        """Test that latency encoding produces correct output shape."""
        features = np.random.rand(13)  # 13 features
        spikes = latency_encode(features, num_steps=100)
        self.assertEqual(spikes.shape, (100, 13))


class TestLIFModel(unittest.TestCase):
    """Test cases for the LIF neural network model."""

    def test_lif_forward_pass(self):
        """Test that the LIF model forward pass works correctly."""
        model = LIFClassifier(input_size=13, hidden_size=64, output_size=4)
        x = torch.rand(50, 1, 13)  # (num_steps, batch_size, input_size)

        spk_out, mem_out = model(x)

        self.assertEqual(spk_out.shape, (50, 1, 4))
        self.assertEqual(mem_out.shape, (50, 1, 4))

    def test_count_spikes(self):
        """Test spike counting utility."""
        spikes = torch.tensor([[[1, 0, 1]], [[0, 1, 0]]])  # 3 spikes total
        count = count_spikes(spikes)
        self.assertEqual(count, 3)


if __name__ == "__main__":
    unittest.main()

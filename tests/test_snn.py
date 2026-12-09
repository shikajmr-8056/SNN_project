# tests/test_snn.py
# Unit tests for spike encoding and the LIF model.
# Run from the project root:
#   python -m pytest tests/test_snn.py -v

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import unittest
import torch
import numpy as np

from snn.spike_encoding import rate_encode, latency_encode
from snn.lif_model import LIFClassifier, count_spikes


class TestSpikeEncoding(unittest.TestCase):

    def test_rate_encode_shape(self):
        """rate_encode of (13, 10) features → shape (50, 13, 10)."""
        features = np.random.rand(13, 10)
        spikes = rate_encode(features, num_steps=50)
        self.assertEqual(spikes.shape, (50, 13, 10))

    def test_rate_encode_binary(self):
        """rate_encode output must contain only 0 and 1."""
        features = np.random.rand(5)
        spikes = rate_encode(features, num_steps=20)
        unique = torch.unique(spikes).tolist()
        for v in unique:
            self.assertIn(v, [0.0, 1.0])

    def test_latency_encode_shape(self):
        """latency_encode of 13 features → shape (100, 13)."""
        features = np.random.rand(13)
        spikes = latency_encode(features, num_steps=100)
        self.assertEqual(spikes.shape, (100, 13))

    def test_latency_encode_one_spike_per_neuron(self):
        """Each neuron fires exactly once in latency encoding."""
        features = np.random.rand(8)
        spikes = latency_encode(features, num_steps=50)
        for col in range(spikes.shape[1]):
            self.assertEqual(int(spikes[:, col].sum().item()), 1)


class TestLIFModel(unittest.TestCase):

    def test_forward_pass_shape(self):
        """LIF forward pass output shape must match (steps, batch, classes)."""
        model = LIFClassifier(input_size=13, hidden_size=64, output_size=4)
        x = torch.rand(50, 1, 13)
        spk_out, mem_out = model(x)
        self.assertEqual(spk_out.shape, (50, 1, 4))
        self.assertEqual(mem_out.shape, (50, 1, 4))

    def test_count_spikes(self):
        """count_spikes returns the correct integer total."""
        spikes = torch.tensor([[[1, 0, 1]], [[0, 1, 0]]])  # 3 spikes
        self.assertEqual(count_spikes(spikes), 3)

    def test_output_is_binary(self):
        """LIF output spikes must be binary (0 or 1)."""
        model = LIFClassifier(input_size=13, hidden_size=32, output_size=4)
        x = torch.rand(20, 1, 13)
        spk_out, _ = model(x)
        unique = torch.unique(spk_out).tolist()
        for v in unique:
            self.assertIn(v, [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()

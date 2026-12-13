"""Spike-based feature encoding utilities."""

from acoustic_snn.encoding.spike_encoding import latency_encode, rate_encode, temporal_encode

__all__ = ["rate_encode", "latency_encode", "temporal_encode"]

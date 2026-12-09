# spike_encoding.py
# Purpose: Convert continuous-valued audio features into spike trains for SNN input.
# Common methods: rate encoding, latency encoding, temporal coding.

import numpy as np
import torch


def rate_encode(features: np.ndarray, num_steps: int = 100, gain: float = 1.0):
    """
    Convert feature values into spike trains using rate encoding.
    Higher feature values produce more spikes over time.

    Args:
        features   : NumPy array of shape (num_features, time_steps) or (num_features,)
        num_steps  : Number of time steps in the spike train
        gain       : Scaling factor applied to features before encoding

    Returns:
        spikes     : PyTorch tensor of shape (num_steps, num_features, ...) with binary values
    """
    features = np.array(features) * gain
    features = np.clip(features, 0, 1)  # Ensure values are between 0 and 1

    # Generate spikes probabilistically
    spike_prob = features
    spikes = np.random.rand(num_steps, *features.shape) < spike_prob

    return torch.tensor(spikes, dtype=torch.float32)


def latency_encode(features: np.ndarray, num_steps: int = 100):
    """
    Convert feature values into spike trains using latency encoding.
    Higher feature values produce earlier spikes.

    Args:
        features   : NumPy array of shape (num_features,)
        num_steps  : Number of time steps in the spike train

    Returns:
        spikes     : PyTorch tensor of shape (num_steps, num_features) with binary values
    """
    features = np.array(features)
    features = np.clip(features, 0, 1)

    # Compute spike times (inverse of feature value)
    spike_times = ((1 - features) * (num_steps - 1)).astype(int)
    spike_times = np.clip(spike_times, 0, num_steps - 1)

    # Create spike tensor
    spikes = np.zeros((num_steps, len(features)))
    for i, spike_time in enumerate(spike_times):
        spikes[spike_time, i] = 1.0

    return torch.tensor(spikes, dtype=torch.float32)


def temporal_encode(features: np.ndarray, num_steps: int = 100):
    """
    Placeholder for temporal (time-based) spike encoding schemes.

    Args:
        features   : NumPy array of shape (num_features, time_steps)
        num_steps  : Number of time steps in the spike train

    Returns:
        spikes     : PyTorch tensor of spike trains
    """
    # TODO: Implement temporal encoding strategy
    print("Temporal encoding to be implemented.")
    return torch.zeros((num_steps, *features.shape), dtype=torch.float32)

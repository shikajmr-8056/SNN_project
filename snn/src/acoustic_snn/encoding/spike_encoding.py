"""Convert continuous-valued feature arrays into binary spike trains."""

import numpy as np
import torch


def rate_encode(features: np.ndarray, num_steps: int = 100, gain: float = 1.0) -> torch.Tensor:
    """
    Rate encoding: each feature value sets the probability of spiking
    at each of the num_steps time steps.

    Args:
        features  : NumPy array, any shape. Values should be in [0, 1]
                    after gain scaling; they are clipped automatically.
        num_steps : Number of time steps to generate.
        gain      : Multiplied with features before clipping.

    Returns:
        Tensor (num_steps, *features.shape), dtype=float32, binary (0/1).
    """
    prob = np.clip(np.asarray(features, dtype=np.float32) * gain, 0.0, 1.0)
    spikes = np.random.rand(num_steps, *prob.shape) < prob
    return torch.tensor(spikes, dtype=torch.float32)


def latency_encode(features: np.ndarray, num_steps: int = 100) -> torch.Tensor:
    """
    Latency encoding: each feature fires exactly once, at a time step
    that is earlier for higher values.

    Args:
        features  : 1-D NumPy array, values in [0, 1].
        num_steps : Total number of time steps.

    Returns:
        Tensor (num_steps, len(features)), dtype=float32, binary (0/1).
    """
    features = np.clip(np.asarray(features, dtype=np.float32), 0.0, 1.0)
    spike_times = np.clip(
        ((1.0 - features) * (num_steps - 1)).astype(int),
        0,
        num_steps - 1,
    )
    spikes = np.zeros((num_steps, len(features)), dtype=np.float32)
    for i, t in enumerate(spike_times):
        spikes[t, i] = 1.0
    return torch.tensor(spikes)


def temporal_encode(features: np.ndarray, num_steps: int = 100) -> torch.Tensor:
    """Placeholder for temporal (time-based) spike encoding schemes."""
    raise NotImplementedError("Temporal encoding is not yet implemented.")

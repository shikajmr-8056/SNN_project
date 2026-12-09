# segmentation.py
# Purpose: Split long audio recordings into short, fixed-length segments (frames/windows).
# This makes it easier to feed audio data into the SNN in manageable chunks.

import numpy as np


def segment_audio(signal: np.ndarray, sample_rate: int, window_size: float = 1.0, hop_size: float = 0.5):
    """
    Divide an audio signal into overlapping or non-overlapping segments.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        window_size : Length of each segment in seconds (default 1.0 s)
        hop_size    : Step between consecutive windows in seconds (default 0.5 s)

    Returns:
        segments    : List of NumPy arrays, each representing one segment
    """
    window_samples = int(window_size * sample_rate)
    hop_samples = int(hop_size * sample_rate)
    segments = []

    start = 0
    while start + window_samples <= len(signal):
        segment = signal[start : start + window_samples]
        segments.append(segment)
        start += hop_samples

    return segments


def pad_or_trim(signal: np.ndarray, target_length: int):
    """
    Ensure an audio segment has exactly target_length samples.
    Pads with zeros if too short, or trims if too long.

    Args:
        signal        : NumPy array of audio samples
        target_length : Desired number of samples

    Returns:
        adjusted_signal : NumPy array of exactly target_length samples
    """
    if len(signal) < target_length:
        pad_width = target_length - len(signal)
        return np.pad(signal, (0, pad_width), mode="constant")
    else:
        return signal[:target_length]

# localization/cross_correlation.py
# Basic cross-correlation approach for time-delay estimation.

import numpy as np
from scipy.signal import correlate


def compute_delay(signal1: np.ndarray, signal2: np.ndarray, sample_rate: int):
    """
    Estimate time delay between two signals via cross-correlation.

    Returns:
        delay_seconds : Time delay in seconds.
        delay_samples : Time delay in integer samples.
    """
    corr = correlate(signal1, signal2, mode="full")
    lags = np.arange(-len(signal1) + 1, len(signal1))
    peak = int(np.argmax(corr))
    delay_samples = int(lags[peak])
    delay_seconds = delay_samples / sample_rate
    return delay_seconds, delay_samples


def delay_to_angle(delay_seconds: float,
                   mic_distance: float = 0.10,
                   speed_of_sound: float = 343.0) -> float:
    """Convert a time delay to an angle of arrival in degrees (-90 to +90)."""
    max_delay = mic_distance / speed_of_sound
    delay_seconds = np.clip(delay_seconds, -max_delay, max_delay)
    sin_theta = (delay_seconds * speed_of_sound) / mic_distance
    return float(np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0))))

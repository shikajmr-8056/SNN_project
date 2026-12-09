# cross_correlation.py
# Purpose: Estimate the time delay between two audio signals using cross-correlation.
# Used for sound source localization based on Time Difference of Arrival (TDOA).

import numpy as np
from scipy.signal import correlate


def compute_time_delay(signal1: np.ndarray, signal2: np.ndarray, sample_rate: int):
    """
    Compute the time delay between two audio signals using cross-correlation.

    Args:
        signal1     : First audio signal (e.g., left channel)
        signal2     : Second audio signal (e.g., right channel)
        sample_rate : Sample rate in Hz

    Returns:
        delay_seconds : Time delay in seconds (positive means signal2 is delayed)
        delay_samples : Time delay in samples
    """
    # Cross-correlation
    correlation = correlate(signal1, signal2, mode="full")
    lags = np.arange(-len(signal1) + 1, len(signal1))

    # Find the lag with maximum correlation
    max_corr_index = np.argmax(correlation)
    delay_samples = lags[max_corr_index]
    delay_seconds = delay_samples / sample_rate

    return delay_seconds, delay_samples


def estimate_direction_from_delay(delay_seconds: float, mic_distance: float = 0.1, speed_of_sound: float = 343.0):
    """
    Estimate the angle of arrival (direction) of sound based on time delay.

    Args:
        delay_seconds  : Time difference of arrival in seconds
        mic_distance   : Distance between microphones in meters (default: 0.1 m = 10 cm)
        speed_of_sound : Speed of sound in m/s (default: 343 m/s at 20°C)

    Returns:
        angle_degrees  : Estimated angle in degrees (-90 to +90)
    """
    # Maximum possible time delay
    max_delay = mic_distance / speed_of_sound

    # Clamp delay to valid range
    delay_seconds = np.clip(delay_seconds, -max_delay, max_delay)

    # Compute angle using arcsin
    sin_theta = (delay_seconds * speed_of_sound) / mic_distance
    sin_theta = np.clip(sin_theta, -1.0, 1.0)  # Ensure valid range for arcsin
    angle_radians = np.arcsin(sin_theta)
    angle_degrees = np.degrees(angle_radians)

    return angle_degrees

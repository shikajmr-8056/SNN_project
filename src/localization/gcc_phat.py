# gcc_phat.py
# Purpose: Implement the Generalized Cross-Correlation with Phase Transform (GCC-PHAT).
# GCC-PHAT is robust to noise and reverberation for TDOA estimation.

import numpy as np
from scipy.signal import correlate
from scipy.fft import fft, ifft


def gcc_phat(signal1: np.ndarray, signal2: np.ndarray, sample_rate: int):
    """
    Compute Time Difference of Arrival (TDOA) using GCC-PHAT method.

    Args:
        signal1     : First audio signal (e.g., left microphone)
        signal2     : Second audio signal (e.g., right microphone)
        sample_rate : Sample rate in Hz

    Returns:
        delay_seconds : Time delay in seconds
        delay_samples : Time delay in samples
    """
    # Ensure signals have the same length
    n = max(len(signal1), len(signal2))
    signal1 = np.pad(signal1, (0, n - len(signal1)), mode="constant")
    signal2 = np.pad(signal2, (0, n - len(signal2)), mode="constant")

    # Compute FFT of both signals
    fft1 = fft(signal1)
    fft2 = fft(signal2)

    # Cross-power spectrum
    cross_spectrum = fft1 * np.conj(fft2)

    # Phase transform (normalize by magnitude)
    gcc_phat_spectrum = cross_spectrum / (np.abs(cross_spectrum) + 1e-10)

    # Inverse FFT to get correlation
    correlation = np.real(ifft(gcc_phat_spectrum))

    # Find peak
    lags = np.arange(-n // 2, n // 2)
    correlation = np.roll(correlation, n // 2)
    max_corr_index = np.argmax(correlation)
    delay_samples = lags[max_corr_index]
    delay_seconds = delay_samples / sample_rate

    return delay_seconds, delay_samples


def estimate_direction_gcc_phat(delay_seconds: float, mic_distance: float = 0.1, speed_of_sound: float = 343.0):
    """
    Estimate the direction of arrival using GCC-PHAT delay estimate.

    Args:
        delay_seconds  : Time delay in seconds (from GCC-PHAT)
        mic_distance   : Distance between microphones in meters
        speed_of_sound : Speed of sound in m/s

    Returns:
        angle_degrees  : Estimated angle in degrees
    """
    max_delay = mic_distance / speed_of_sound
    delay_seconds = np.clip(delay_seconds, -max_delay, max_delay)

    sin_theta = (delay_seconds * speed_of_sound) / mic_distance
    sin_theta = np.clip(sin_theta, -1.0, 1.0)
    angle_radians = np.arcsin(sin_theta)
    angle_degrees = np.degrees(angle_radians)

    return angle_degrees

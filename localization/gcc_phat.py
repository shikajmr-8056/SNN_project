# localization/gcc_phat.py
# Generalized Cross-Correlation with Phase Transform (GCC-PHAT).
# More robust than plain cross-correlation in noisy or reverberant rooms.

import numpy as np
from scipy.fft import fft, ifft


def gcc_phat(signal1: np.ndarray, signal2: np.ndarray, sample_rate: int):
    """
    Estimate the time delay between two microphone signals using GCC-PHAT.

    Args:
        signal1, signal2 : Audio arrays (left and right channel).
        sample_rate      : Sample rate in Hz.

    Returns:
        delay_seconds : Time delay in seconds.
        delay_samples : Time delay in integer samples.
    """
    n = max(len(signal1), len(signal2))
    s1 = np.pad(signal1, (0, n - len(signal1)))
    s2 = np.pad(signal2, (0, n - len(signal2)))

    F1 = fft(s1)
    F2 = fft(s2)
    cross = F1 * np.conj(F2)
    gcc   = cross / (np.abs(cross) + 1e-10)        # phase normalisation
    corr  = np.real(ifft(gcc))

    # Shift so that lag=0 is in the centre
    corr  = np.roll(corr, n // 2)
    lags  = np.arange(-n // 2, n // 2)
    peak  = int(np.argmax(corr))
    delay_samples = int(lags[peak])
    delay_seconds = delay_samples / sample_rate
    return delay_seconds, delay_samples


def delay_to_angle(delay_seconds: float,
                   mic_distance: float = 0.10,
                   speed_of_sound: float = 343.0) -> float:
    """
    Convert a time delay to an angle of arrival in degrees.

    Returns a value between -90° (left) and +90° (right).
    """
    max_delay = mic_distance / speed_of_sound
    delay_seconds = np.clip(delay_seconds, -max_delay, max_delay)
    sin_theta = (delay_seconds * speed_of_sound) / mic_distance
    return float(np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0))))

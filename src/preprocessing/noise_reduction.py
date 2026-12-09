# noise_reduction.py
# Purpose: Reduce background noise from audio signals to improve detection accuracy.
# Uses spectral gating or similar techniques.

import numpy as np


def reduce_noise(signal: np.ndarray, sample_rate: int):
    """
    Apply noise reduction to an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz

    Returns:
        cleaned_signal : Audio with reduced background noise
    """
    # TODO: Implement noise reduction using noisereduce library or spectral subtraction
    # Example:
    # import noisereduce as nr
    # cleaned_signal = nr.reduce_noise(y=signal, sr=sample_rate)
    # return cleaned_signal

    print("Noise reduction to be implemented.")
    return signal  # Placeholder: return unmodified signal


def apply_bandpass_filter(signal: np.ndarray, sample_rate: int, lowcut: float, highcut: float):
    """
    Apply a bandpass filter to retain frequencies between lowcut and highcut.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        lowcut      : Low cutoff frequency in Hz
        highcut     : High cutoff frequency in Hz

    Returns:
        filtered_signal : Bandpass-filtered audio signal
    """
    from scipy.signal import butter, filtfilt

    nyquist = 0.5 * sample_rate
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(N=4, Wn=[low, high], btype="band")
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal

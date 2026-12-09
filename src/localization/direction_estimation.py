# direction_estimation.py
# Purpose: High-level interface for sound source direction estimation.
# Combines TDOA methods with angle calculation.

import numpy as np
from .gcc_phat import gcc_phat, estimate_direction_gcc_phat
from .cross_correlation import compute_time_delay, estimate_direction_from_delay


def estimate_sound_direction(left_channel: np.ndarray, right_channel: np.ndarray, sample_rate: int, 
                             method: str = "gcc_phat", mic_distance: float = 0.1):
    """
    Estimate the direction of a sound source from stereo audio.

    Args:
        left_channel  : Left microphone signal
        right_channel : Right microphone signal
        sample_rate   : Sample rate in Hz
        method        : "gcc_phat" or "cross_correlation"
        mic_distance  : Distance between microphones in meters

    Returns:
        angle_degrees : Estimated angle in degrees (-90 to +90)
                        Negative = sound from left, Positive = sound from right
    """
    if method == "gcc_phat":
        delay_seconds, _ = gcc_phat(left_channel, right_channel, sample_rate)
        angle = estimate_direction_gcc_phat(delay_seconds, mic_distance)
    elif method == "cross_correlation":
        delay_seconds, _ = compute_time_delay(left_channel, right_channel, sample_rate)
        angle = estimate_direction_from_delay(delay_seconds, mic_distance)
    else:
        raise ValueError(f"Unknown method: {method}")

    return angle


def localize_multiple_sources(audio_channels: list, sample_rate: int, method: str = "gcc_phat"):
    """
    Placeholder for multi-source localization using array processing.

    Args:
        audio_channels : List of audio signals from multiple microphones
        sample_rate    : Sample rate in Hz
        method         : Localization method

    Returns:
        directions     : List of estimated directions for detected sound sources
    """
    # TODO: Implement beamforming or multi-source TDOA
    print("Multi-source localization to be implemented.")
    return []


def visualize_direction(angle_degrees: float):
    """
    Print and optionally visualize the estimated sound direction.

    Args:
        angle_degrees : Estimated angle in degrees
    """
    print(f"Estimated sound direction: {angle_degrees:.2f}°")

    if angle_degrees < -10:
        print("Sound is coming from the LEFT")
    elif angle_degrees > 10:
        print("Sound is coming from the RIGHT")
    else:
        print("Sound is coming from the CENTER")

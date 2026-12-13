"""High-level interface for estimating sound direction from two microphone channels."""

import numpy as np

from acoustic_snn.localization.cross_correlation import compute_delay, delay_to_angle as cc_angle
from acoustic_snn.localization.gcc_phat import delay_to_angle as gcc_angle, gcc_phat
from acoustic_snn.utils.config import LOCALIZATION_METHOD, MIC_DISTANCE, SPEED_OF_SOUND


def estimate_direction(
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int,
    method: str = LOCALIZATION_METHOD,
) -> float:
    """
    Estimate the direction of a sound source from two microphone channels.

    Returns:
        angle : Degrees. Negative = left, positive = right, 0 = centre.
    """
    if method == "gcc_phat":
        delay, _ = gcc_phat(left, right, sample_rate)
        return gcc_angle(delay, MIC_DISTANCE, SPEED_OF_SOUND)
    elif method == "cross_correlation":
        delay, _ = compute_delay(left, right, sample_rate)
        return cc_angle(delay, MIC_DISTANCE, SPEED_OF_SOUND)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'gcc_phat' or 'cross_correlation'.")


def describe_direction(angle: float) -> str:
    """Return a human-readable description of a direction angle."""
    if angle < -10:
        return f"{angle:.1f}° — sound is coming from the LEFT"
    elif angle > 10:
        return f"{angle:.1f}° — sound is coming from the RIGHT"
    else:
        return f"{angle:.1f}° — sound is coming from the CENTRE"


def localize_multiple_sources(audio_channels: list, sample_rate: int, method: str = LOCALIZATION_METHOD):
    """Placeholder for multi-source array localization (4-channel geometry not yet calibrated)."""
    raise NotImplementedError("Multi-channel 360-degree array localization is not yet implemented.")

# localization/direction.py
# High-level interface: given a stereo signal, return the estimated
# direction of the sound source in degrees.

import numpy as np

from localization.gcc_phat import gcc_phat, delay_to_angle as gcc_angle
from localization.cross_correlation import compute_delay, delay_to_angle as cc_angle
from snn.config import MIC_DISTANCE, SPEED_OF_SOUND, LOCALIZATION_METHOD


def estimate_direction(left: np.ndarray, right: np.ndarray,
                       sample_rate: int,
                       method: str = LOCALIZATION_METHOD) -> float:
    """
    Estimate the direction of a sound source from two microphone channels.

    Args:
        left, right : Mono audio arrays for each microphone channel.
        sample_rate : Sample rate in Hz.
        method      : "gcc_phat" (default) or "cross_correlation".

    Returns:
        angle : Degrees.  Negative = left, positive = right, 0 = centre.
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

"""Sound source localization via TDOA (GCC-PHAT, SRP-PHAT, and cross-correlation)."""

from acoustic_snn.localization.array_360 import ArrayLocalizer360, LocalizationEstimate
from acoustic_snn.localization.cross_correlation import compute_delay, delay_to_angle as cc_delay_to_angle
from acoustic_snn.localization.direction import describe_direction, estimate_direction, localize_multiple_sources
from acoustic_snn.localization.gcc_phat import delay_to_angle as gcc_delay_to_angle, gcc_phat

__all__ = [
    "ArrayLocalizer360",
    "LocalizationEstimate",
    "compute_delay",
    "cc_delay_to_angle",
    "gcc_phat",
    "gcc_delay_to_angle",
    "estimate_direction",
    "describe_direction",
    "localize_multiple_sources",
]

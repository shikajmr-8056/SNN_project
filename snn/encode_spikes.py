# snn/encode_spikes.py
# Stage 3 of the data pipeline.
#
# Reads each MFCC array from results/reports/, normalises each
# coefficient row to [0, 1], then generates a binary spike train
# using probabilistic rate encoding (10 Bernoulli samples per frame).
#
# Expected input shape:  (13, 126)
# Expected output shape: (1260, 13)  — stored as uint8
#
# Run from the project root:
#   python -m snn.encode_spikes

import numpy as np

from snn.config import (
    ORIGINAL_FILES,
    REPORTS_DIR,
    STEPS_PER_FRAME,
    RANDOM_SEED,
)

rng = np.random.default_rng(seed=RANDOM_SEED)


def encode(mfcc: np.ndarray) -> np.ndarray:
    """
    Convert MFCC array (13, T) to a spike train (T*STEPS_PER_FRAME, 13).
    Each coefficient is normalised to [0,1] and used as a firing probability.
    """
    minimum = mfcc.min(axis=1, keepdims=True)
    maximum = mfcc.max(axis=1, keepdims=True)
    span = maximum - minimum

    # Probabilities shape: (T, 13)
    probabilities = np.divide(
        mfcc - minimum,
        span,
        out=np.zeros_like(mfcc, dtype=np.float32),
        where=span > 0,
    ).T

    # Random draws: (T, STEPS_PER_FRAME, 13)
    draws = rng.random((probabilities.shape[0], STEPS_PER_FRAME, probabilities.shape[1]))
    spikes = draws < probabilities[:, None, :]

    # Flatten time dimension: (T*STEPS_PER_FRAME, 13)
    return spikes.reshape(-1, probabilities.shape[1]).astype(np.uint8)


def encode_label(label: str) -> None:
    """Load one MFCC array, encode it, and save the spike array."""
    source = REPORTS_DIR / f"{label}_mfcc.npy"
    if not source.is_file():
        print(f"  MISSING: {source}")
        return

    mfcc = np.load(source)
    if not np.isfinite(mfcc).all():
        print(f"  {label}: MFCC contains non-finite values — skipping.")
        return

    spikes = encode(mfcc)
    destination = REPORTS_DIR / f"{label}_spikes.npy"
    np.save(destination, spikes)

    print(
        f"  {label}: MFCC={mfcc.shape} → spikes={spikes.shape} | "
        f"total spikes={int(spikes.sum())} | "
        f"fraction={spikes.mean():.3f} → {destination}"
    )


def main():
    print("=== Stage 3: Encode spike trains ===")
    for label in ORIGINAL_FILES:
        encode_label(label)
    print("Done.")


if __name__ == "__main__":
    main()

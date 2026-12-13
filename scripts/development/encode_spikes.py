from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT / "outputs" / "results" / "mfcc_examples"
OUTPUT_DIR = PROJECT / "outputs" / "results" / "spike_examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STEPS_PER_FRAME = 10
rng = np.random.default_rng(seed=42)


def encode(mfcc):
    # Input: (13 coefficients, 126 audio frames)
    minimum = mfcc.min(axis=1, keepdims=True)
    maximum = mfcc.max(axis=1, keepdims=True)
    span = maximum - minimum

    probabilities = np.divide(
        mfcc - minimum,
        span,
        out=np.zeros_like(mfcc, dtype=np.float32),
        where=span > 0,
    ).T  # (126 frames, 13 coefficients)

    random_values = rng.random(
        (probabilities.shape[0], STEPS_PER_FRAME, probabilities.shape[1])
    )
    spikes = random_values < probabilities[:, None, :]
    return spikes.reshape(-1, probabilities.shape[1]).astype(np.uint8)


for name in ("alarm", "siren", "impact", "machinery"):
    source = INPUT_DIR / f"{name}_mfcc.npy"
    if not source.is_file():
        print(f"Missing: {source}")
        continue

    mfcc = np.load(source)
    if mfcc.shape != (13, 126) or not np.isfinite(mfcc).all():
        print(f"Invalid MFCC data: {source} has shape {mfcc.shape}")
        continue

    spikes = encode(mfcc)
    destination = OUTPUT_DIR / f"{name}_spikes.npy"
    np.save(destination, spikes)

    print(
        f"{name}: shape={spikes.shape}, "
        f"spikes={int(spikes.sum())}, "
        f"spike fraction={spikes.mean():.3f}"
    )
    print(f"  Saved: {destination}")
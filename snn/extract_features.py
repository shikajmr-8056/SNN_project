# snn/extract_features.py
# Stage 2 of the data pipeline.
#
# Reads each prepared 2-second WAV from sounds/prepared/,
# computes 13 MFCC coefficients, and saves the result as a NumPy
# array (.npy) in results/reports/.
#
# Expected output shape: (13, 126)  — 13 coefficients × 126 time frames.
#
# Run from the project root:
#   python -m snn.extract_features

import numpy as np
import librosa

from snn.config import (
    ORIGINAL_FILES,
    PREPARED_DIR,
    REPORTS_DIR,
    N_MFCC,
    N_FFT,
    HOP_LENGTH,
)


def extract_mfcc_for_label(label: str) -> None:
    """Load prepared WAV and save its MFCC array."""
    # e.g.  sounds/prepared/alarms/alarm_example.wav
    category_dir = PREPARED_DIR / (label + "s")
    source = category_dir / f"{label}_example.wav"

    if not source.is_file():
        print(f"  MISSING: {source}")
        return

    audio, sample_rate = librosa.load(source, sr=None, mono=True)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = REPORTS_DIR / f"{label}_mfcc.npy"
    np.save(destination, mfcc)

    print(
        f"  {label}: {len(audio)/sample_rate:.2f} s | "
        f"{sample_rate} Hz | shape={mfcc.shape} | "
        f"finite={np.isfinite(mfcc).all()} → {destination}"
    )


def main():
    print("=== Stage 2: Extract MFCC features ===")
    for label in ORIGINAL_FILES:
        extract_mfcc_for_label(label)
    print("Done.")


if __name__ == "__main__":
    main()

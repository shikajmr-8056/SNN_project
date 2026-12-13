"""Stage 2 of the proof-of-concept pipeline: extract MFCC arrays from example clips."""

import librosa
import numpy as np

from acoustic_snn.utils.config import (
    HOP_LENGTH,
    MFCC_EXAMPLES_DIR,
    N_FFT,
    N_MFCC,
    ORIGINAL_FILES,
    PREPARED_DIR,
)


def extract_mfcc_for_label(label: str) -> None:
    """Load prepared example WAV and save its MFCC array."""
    category_dir = PREPARED_DIR / ("machinery" if label == "machinery" else label + "s")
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

    MFCC_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    destination = MFCC_EXAMPLES_DIR / f"{label}_mfcc.npy"
    np.save(destination, mfcc)

    print(
        f"  {label}: {len(audio)/sample_rate:.2f} s | "
        f"{sample_rate} Hz | shape={mfcc.shape} | "
        f"finite={np.isfinite(mfcc).all()} -> {destination}"
    )


def main():
    print("=== Stage 2: Extract MFCC features ===")
    for label in ORIGINAL_FILES:
        extract_mfcc_for_label(label)
    print("Done.")


if __name__ == "__main__":
    main()

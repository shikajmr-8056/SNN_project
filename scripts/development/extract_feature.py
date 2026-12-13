from pathlib import Path

import librosa
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT / "dataset" / "processed"
OUTPUT_DIR = PROJECT / "outputs" / "results" / "mfcc_examples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_FOR = {
    "alarm": "alarms",
    "siren": "sirens",
    "impact": "impacts",
    "machinery": "machinery",
}

for name, cat in CATEGORY_FOR.items():
    source = INPUT_DIR / cat / f"{name}_example.wav"

    if not source.is_file():
        print(f"Missing: {source}")
        continue

    audio, sample_rate = librosa.load(source, sr=None, mono=True)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13,
        n_fft=1024,
        hop_length=256,
    )

    destination = OUTPUT_DIR / f"{name}_mfcc.npy"
    np.save(destination, mfcc)

    print(
        f"{name}: audio={len(audio) / sample_rate:.2f} s, "
        f"sample_rate={sample_rate} Hz, "
        f"MFCC shape={mfcc.shape}, "
        f"finite={np.isfinite(mfcc).all()}"
    )
    print(f"  Saved: {destination}")
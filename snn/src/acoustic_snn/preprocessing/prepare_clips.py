"""Stage 1 of the proof-of-concept pipeline: prepare one 2-second example WAV per class."""

import librosa
import numpy as np
import soundfile as sf

from acoustic_snn.utils.config import (
    CLIP_SECONDS,
    ORIGINAL_FILES,
    PREPARED_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def prepare_one(label: str, source_path, output_dir) -> None:
    """Resample, trim/pad, and save one audio clip."""
    if not source_path.is_file():
        print(f"  MISSING source file: {source_path}")
        return

    audio, _ = librosa.load(source_path, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS)
    actual_seconds = len(audio) / SAMPLE_RATE

    if len(audio) < TARGET_SAMPLES:
        audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
        action = "padded with silence"
    else:
        audio = audio[:TARGET_SAMPLES]
        action = "first 2 s selected"

    category_dir = output_dir / ("machinery" if label == "machinery" else label + "s")
    category_dir.mkdir(parents=True, exist_ok=True)
    destination = category_dir / f"{label}_example.wav"

    sf.write(destination, audio, SAMPLE_RATE)
    print(f"  {label}: {actual_seconds:.2f} s of audio — {action} -> {destination}")


def main():
    print("=== Stage 1: Prepare 2-second clips ===")
    for label, source_path in ORIGINAL_FILES.items():
        prepare_one(label, source_path, PREPARED_DIR)
    print("Done.")


if __name__ == "__main__":
    main()

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT / "dataset" / "processed"
SAMPLE_RATE = 16000
CLIP_SECONDS = 2
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

FILES = {
    "alarm": PROJECT / "dataset/raw/alarms/alarm_clip.wav",
    "siren": PROJECT / "dataset/raw/sirens/audiopapkin-medical-ambulance-siren-290716.mp3",
    "impact": PROJECT / "dataset/raw/impacts/floraphonic-metal-hit-10-193281.mp3",
    "machinery": PROJECT / "dataset/raw/machinery/freesound_community-industrial-machine-cycle-73890.mp3",
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for label, source in FILES.items():
        if not source.is_file():
            print(f"Missing: {source}")
            continue

        audio, sr = librosa.load(
            source, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS
        )

        original_duration = len(audio) / sr

        if len(audio) < TARGET_SAMPLES:
            audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
            action = "padded with silence"
        else:
            audio = audio[:TARGET_SAMPLES]
            action = "first 2 seconds selected"

        cat_dir = OUTPUT / ("machinery" if label == "machinery" else label + "s")
        cat_dir.mkdir(parents=True, exist_ok=True)
        destination = cat_dir / f"{label}_example.wav"
        sf.write(destination, audio, SAMPLE_RATE)
        print(
            f"{label}: {original_duration:.2f} s of audio; "
            f"{action}; saved {destination}"
        )


if __name__ == "__main__":
    main()
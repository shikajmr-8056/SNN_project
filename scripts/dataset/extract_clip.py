from pathlib import Path
import sys

import librosa
import soundfile as sf


if len(sys.argv) != 2:
    print("Usage: python scripts/dataset/extract_clip.py START_SECONDS")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
start_seconds = float(sys.argv[1])
source = PROJECT_ROOT / "dataset" / "raw" / "alarms" / "sample.mp3"
output = PROJECT_ROOT / "dataset" / "raw" / "alarms" / "alarm_clip.wav"

audio, sample_rate = librosa.load(
    str(source),
    sr=None,
    mono=True,
    offset=start_seconds,
    duration=10,
)

if len(audio) == 0:
    print("No audio found at that start time.")
    sys.exit(1)

sf.write(str(output), audio, sample_rate)
print(f"Saved {len(audio) / sample_rate:.1f} seconds to {output}")
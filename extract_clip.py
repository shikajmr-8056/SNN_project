import sys

import librosa
import soundfile as sf


if len(sys.argv) != 2:
    print("Usage: python extract_clip.py START_SECONDS")
    sys.exit(1)

start_seconds = float(sys.argv[1])
source = r"dataset\raw\alarms\sample.mp3"
output = r"dataset\raw\alarms\alarm_clip.wav"

audio, sample_rate = librosa.load(
    source,
    sr=None,
    mono=True,
    offset=start_seconds,
    duration=10,
)

if len(audio) == 0:
    print("No audio found at that start time.")
    sys.exit(1)

sf.write(output, audio, sample_rate)
print(f"Saved {len(audio) / sample_rate:.1f} seconds to {output}")
import sys

import numpy as np

from acoustic_snn.audio.loader import get_audio_info, load_audio
from acoustic_snn.audio.visualizer import plot_spectrogram, plot_waveform


if len(sys.argv) != 2:
    print(r"Usage: python scripts/diagnostics/inspect_audio.py dataset\raw\alarms\sample.mp3")
    sys.exit(1)

file_path = sys.argv[1]

get_audio_info(file_path)
signal, sample_rate = load_audio(file_path, sample_rate=None, mono=True)

print(f"Loaded samples: {len(signal)}")
print(f"Duration: {len(signal) / sample_rate:.2f} seconds")
print(f"Peak amplitude: {np.max(np.abs(signal)):.4f}")

plot_waveform(signal, sample_rate)
plot_spectrogram(signal, sample_rate)
# audio/inspect.py
# Command-line tool: print metadata and display plots for any audio file.
#
# Usage (from the project root):
#   python -m audio.inspect sounds\original\alarms\alarm_clip.wav

import sys
import numpy as np

from audio.loader import load_audio, print_info
from audio.visualizer import plot_waveform, plot_spectrogram


def main():
    if len(sys.argv) != 2:
        print("Usage:  python -m audio.inspect <path-to-audio-file>")
        print("Example: python -m audio.inspect sounds\\original\\alarms\\alarm_clip.wav")
        sys.exit(1)

    file_path = sys.argv[1]
    print_info(file_path)

    signal, sample_rate = load_audio(file_path, sample_rate=None, mono=True)
    print(f"Samples  : {len(signal)}")
    print(f"Duration : {len(signal) / sample_rate:.2f} s")
    print(f"Peak amp : {np.max(np.abs(signal)):.4f}")

    plot_waveform(signal, sample_rate)
    plot_spectrogram(signal, sample_rate)


if __name__ == "__main__":
    main()

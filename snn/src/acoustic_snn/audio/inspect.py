"""Command-line tool to inspect metadata and plots for one audio file."""

import sys
import numpy as np

from acoustic_snn.audio.loader import load_audio, print_info
from acoustic_snn.audio.visualizer import plot_spectrogram, plot_waveform


def main():
    if len(sys.argv) != 2:
        print("Usage:  python -m acoustic_snn.audio.inspect <path-to-audio-file>")
        print("Example: python -m acoustic_snn.audio.inspect dataset\\raw\\alarms\\alarm_clip.wav")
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

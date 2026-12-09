# audio/visualizer.py
# Plot waveforms, spectrograms and MFCC heatmaps using Matplotlib.

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_waveform(signal: np.ndarray, sample_rate: int, title: str = "Waveform") -> None:
    """Time-domain amplitude plot."""
    time = np.linspace(0, len(signal) / sample_rate, num=len(signal))
    plt.figure(figsize=(10, 3))
    plt.plot(time, signal, linewidth=0.6)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


def plot_spectrogram(signal: np.ndarray, sample_rate: int, title: str = "Mel Spectrogram") -> None:
    """Mel spectrogram in decibels."""
    mel = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel_db, sr=sample_rate, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_mfcc(signal: np.ndarray, sample_rate: int, n_mfcc: int = 13, title: str = "MFCCs") -> None:
    """MFCC coefficient heatmap."""
    mfccs = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=n_mfcc)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfccs, sr=sample_rate, x_axis="time")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.show()

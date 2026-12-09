# audio_visualizer.py
# Purpose: Visualize audio signals, spectrograms, and feature maps using Matplotlib.
# Helps inspect data quality and understand signal characteristics.

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display


def plot_waveform(signal: np.ndarray, sample_rate: int, title: str = "Audio Waveform"):
    """
    Plot the time-domain waveform of an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        title       : Title of the plot
    """
    time = np.linspace(0, len(signal) / sample_rate, num=len(signal))
    plt.figure(figsize=(10, 3))
    plt.plot(time, signal, linewidth=0.6)
    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.show()


def plot_spectrogram(signal: np.ndarray, sample_rate: int, title: str = "Spectrogram"):
    """
    Plot a Mel spectrogram of an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        title       : Title of the plot
    """
    mel_spec = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mel_spec_db, sr=sample_rate, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_mfcc(signal: np.ndarray, sample_rate: int, n_mfcc: int = 13, title: str = "MFCCs"):
    """
    Plot MFCC (Mel-Frequency Cepstral Coefficients) of an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        n_mfcc      : Number of MFCC coefficients to compute
        title       : Title of the plot
    """
    mfccs = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=n_mfcc)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(mfccs, sr=sample_rate, x_axis="time")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.show()

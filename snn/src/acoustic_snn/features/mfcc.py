"""Audio feature extraction utilities."""

import librosa
import numpy as np


def extract_mfcc(
    signal: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 13,
    n_fft: int = 2048,
    hop_length: int = 512,
):
    """Return MFCC array of shape (n_mfcc, time_steps)."""
    return librosa.feature.mfcc(
        y=signal,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )


def extract_mel_spectrogram(
    signal: np.ndarray,
    sample_rate: int,
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
):
    """Return Mel spectrogram in dB, shape (n_mels, time_steps)."""
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return librosa.power_to_db(mel, ref=np.max)


def extract_zero_crossing_rate(signal: np.ndarray, hop_length: int = 512):
    """Compute the zero-crossing rate of an audio signal."""
    return librosa.feature.zero_crossing_rate(signal, hop_length=hop_length)


def extract_spectral_centroid(signal: np.ndarray, sample_rate: int, hop_length: int = 512):
    """Compute the spectral centroid (brightness measure) of an audio signal."""
    return librosa.feature.spectral_centroid(y=signal, sr=sample_rate, hop_length=hop_length)

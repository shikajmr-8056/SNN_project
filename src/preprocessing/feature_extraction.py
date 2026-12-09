# feature_extraction.py
# Purpose: Extract meaningful features from audio signals (e.g., MFCCs, spectrograms).
# These features serve as input to the spiking neural network.

import numpy as np
import librosa


def extract_mfcc(signal: np.ndarray, sample_rate: int, n_mfcc: int = 13, n_fft: int = 2048, hop_length: int = 512):
    """
    Extract MFCC (Mel-Frequency Cepstral Coefficients) from an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        n_mfcc      : Number of MFCC coefficients to extract
        n_fft       : FFT window size
        hop_length  : Number of samples between successive frames

    Returns:
        mfccs       : NumPy array of shape (n_mfcc, time_steps)
    """
    mfccs = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    return mfccs


def extract_mel_spectrogram(signal: np.ndarray, sample_rate: int, n_mels: int = 128, n_fft: int = 2048, hop_length: int = 512):
    """
    Extract Mel spectrogram from an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        n_mels      : Number of Mel frequency bins
        n_fft       : FFT window size
        hop_length  : Number of samples between successive frames

    Returns:
        mel_spec    : NumPy array of shape (n_mels, time_steps)
    """
    mel_spec = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    return mel_spec_db


def extract_zero_crossing_rate(signal: np.ndarray, hop_length: int = 512):
    """
    Compute the zero-crossing rate of an audio signal.
    Useful for distinguishing voiced vs unvoiced sounds.

    Args:
        signal      : NumPy array of audio samples
        hop_length  : Number of samples between successive frames

    Returns:
        zcr         : NumPy array of zero-crossing rate over time
    """
    zcr = librosa.feature.zero_crossing_rate(signal, hop_length=hop_length)
    return zcr


def extract_spectral_centroid(signal: np.ndarray, sample_rate: int, hop_length: int = 512):
    """
    Compute the spectral centroid (brightness measure) of an audio signal.

    Args:
        signal      : NumPy array of audio samples
        sample_rate : Sample rate in Hz
        hop_length  : Number of samples between successive frames

    Returns:
        centroid    : NumPy array of spectral centroid over time
    """
    centroid = librosa.feature.spectral_centroid(y=signal, sr=sample_rate, hop_length=hop_length)
    return centroid

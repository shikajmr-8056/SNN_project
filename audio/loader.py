# audio/loader.py
# Load audio files from disk into NumPy arrays.
# Supports WAV, MP3, FLAC and other formats via librosa.

import numpy as np
import librosa
import soundfile as sf


def load_audio(file_path: str, sample_rate: int = 22050, mono: bool = True):
    """
    Load an audio file.

    Args:
        file_path   : Path to the audio file.
        sample_rate : Target sample rate in Hz (None keeps the original).
        mono        : Convert to single channel if True.

    Returns:
        signal      : NumPy float32 array of samples, range ≈ [-1, 1].
        sample_rate : Integer sample rate.
    """
    signal, sr = librosa.load(file_path, sr=sample_rate, mono=mono)
    return signal, sr


def load_stereo(file_path: str, sample_rate: int = 22050):
    """
    Load audio as two channels (left, right) for localization.
    If the file is mono, the single channel is duplicated.

    Returns:
        signal      : NumPy array of shape (2, N).
        sample_rate : Integer sample rate.
    """
    signal, sr = librosa.load(file_path, sr=sample_rate, mono=False)
    if signal.ndim == 1:
        signal = np.stack([signal, signal], axis=0)
    return signal, sr


def print_info(file_path: str) -> None:
    """Print metadata for an audio file without fully loading it."""
    info = sf.info(file_path)
    print(f"File        : {file_path}")
    print(f"Channels    : {info.channels}")
    print(f"Sample rate : {info.samplerate} Hz")
    print(f"Duration    : {info.duration:.2f} s")
    print(f"Format      : {info.format} / {info.subtype}")

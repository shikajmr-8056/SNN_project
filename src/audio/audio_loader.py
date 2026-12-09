# audio_loader.py
# Purpose: Load audio files from disk into NumPy arrays for further processing.
# Supports WAV and other formats via librosa. Returns the audio signal and sample rate.

import librosa
import numpy as np


def load_audio(file_path: str, sample_rate: int = 22050, mono: bool = True):
    """
    Load an audio file and return the signal and its sample rate.

    Args:
        file_path  : Path to the audio file (WAV, MP3, FLAC, etc.)
        sample_rate: Target sample rate in Hz. Set to None to keep original.
        mono       : If True, convert to mono (single channel).

    Returns:
        signal      : NumPy array of audio samples (float32, range [-1, 1])
        sample_rate : Integer sample rate of the loaded audio
    """
    signal, sr = librosa.load(file_path, sr=sample_rate, mono=mono)
    return signal, sr


def load_stereo_audio(file_path: str, sample_rate: int = 22050):
    """
    Load audio file as stereo (two channels) for use in sound localization.

    Returns:
        signal      : NumPy array of shape (2, N) — left and right channels
        sample_rate : Integer sample rate
    """
    signal, sr = librosa.load(file_path, sr=sample_rate, mono=False)

    # If the file is mono, duplicate it into two channels
    if signal.ndim == 1:
        signal = np.stack([signal, signal], axis=0)

    return signal, sr


def get_audio_info(file_path: str):
    """
    Print basic information about an audio file without fully loading it.

    Args:
        file_path: Path to the audio file.
    """
    import soundfile as sf

    info = sf.info(file_path)
    print(f"File       : {file_path}")
    print(f"Channels   : {info.channels}")
    print(f"Sample Rate: {info.samplerate} Hz")
    print(f"Duration   : {info.duration:.2f} seconds")
    print(f"Format     : {info.format} / {info.subtype}")

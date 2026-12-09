# audio/processing.py
# Signal processing helpers: noise reduction, bandpass filter, segmentation.

import numpy as np


# ── Noise reduction ───────────────────────────────────────────────────────────

def reduce_noise(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Reduce background noise.
    NOT YET IMPLEMENTED — returns the signal unchanged.
    To enable, install noisereduce:  pip install noisereduce
    """
    # import noisereduce as nr
    # return nr.reduce_noise(y=signal, sr=sample_rate)
    return signal


def bandpass_filter(signal: np.ndarray, sample_rate: int,
                    lowcut: float, highcut: float) -> np.ndarray:
    """
    Remove frequencies below lowcut Hz and above highcut Hz.
    Uses a 4th-order Butterworth filter.
    """
    from scipy.signal import butter, filtfilt
    nyq = 0.5 * sample_rate
    b, a = butter(N=4, Wn=[lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signal)


# ── Segmentation ──────────────────────────────────────────────────────────────

def segment_audio(signal: np.ndarray, sample_rate: int,
                  window_sec: float = 1.0, hop_sec: float = 0.5) -> list:
    """
    Split a long signal into overlapping fixed-length windows.

    Returns:
        List of NumPy arrays, each of length  window_sec * sample_rate.
    """
    win  = int(window_sec * sample_rate)
    hop  = int(hop_sec    * sample_rate)
    segs = []
    start = 0
    while start + win <= len(signal):
        segs.append(signal[start : start + win])
        start += hop
    return segs


def pad_or_trim(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Ensure signal is exactly target_length samples (zero-pad or trim)."""
    if len(signal) < target_length:
        return np.pad(signal, (0, target_length - len(signal)))
    return signal[:target_length]


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_mfcc(signal: np.ndarray, sample_rate: int,
                 n_mfcc: int = 13, n_fft: int = 2048, hop_length: int = 512):
    """Return MFCC array of shape (n_mfcc, time_steps)."""
    import librosa
    return librosa.feature.mfcc(y=signal, sr=sample_rate,
                                 n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)


def extract_mel_spectrogram(signal: np.ndarray, sample_rate: int,
                             n_mels: int = 128, n_fft: int = 2048,
                             hop_length: int = 512):
    """Return Mel spectrogram in dB, shape (n_mels, time_steps)."""
    import librosa
    mel = librosa.feature.melspectrogram(y=signal, sr=sample_rate,
                                          n_mels=n_mels, n_fft=n_fft,
                                          hop_length=hop_length)
    return librosa.power_to_db(mel, ref=np.max)

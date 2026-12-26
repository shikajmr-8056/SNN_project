"""Unified DSP feature extraction for Mode 2 Machine Monitoring (identical for train & live inference).

Provides DC/subsonic filtering, active-signal RMS normalization (for microphone/distance invariance),
and a rich multi-feature spectro-temporal bank combining:
  - Log-Mel spectrogram (64 bands)
  - Temporal delta Log-Mel (64 bands)
  - Frame-aligned acoustic fault descriptors (10 channels):
      centroid, bandwidth, rolloff, flatness, spectral flux, spectral kurtosis,
      low/mid/high band energy ratios, and frame crest factor.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt
import librosa

from acoustic_snn.preprocessing.pipeline_transform import compute_rms_dbfs, prepare_audio_window
from acoustic_snn.utils.config import N_FFT, SAMPLE_RATE, SILENCE_DB_THRESHOLD, TARGET_SAMPLES

MODE2_N_MELS = 64
MODE2_HOP_LENGTH = 512
MODE2_TARGET_FRAMES = 62
MODE2_DESC_CHANNELS = 10
MODE2_IN_CHANNELS = MODE2_N_MELS * 2 + MODE2_DESC_CHANNELS  # 138

_HP_SOS_CACHE: dict[tuple[int, float], np.ndarray] = {}
_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_HANN_CACHE: dict[int, np.ndarray] = {}
_FREQ_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_mel_fb(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    key = (int(sample_rate), int(n_fft), int(n_mels))
    fb = _MEL_FB_CACHE.get(key)
    if fb is None:
        fb = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=50.0, fmax=float(sample_rate) / 2.0
        ).astype(np.float32)
        _MEL_FB_CACHE[key] = fb
    return fb


def _fast_stft_mag(wav: np.ndarray, n_fft: int, hop_length: int, target_frames: int) -> np.ndarray:
    """Pure NumPy centered Hann STFT magnitude `(n_fft//2+1, target_frames)` — identical framing to librosa."""
    win = _HANN_CACHE.get(n_fft)
    if win is None:
        win = np.hanning(n_fft + 1)[:-1].astype(np.float32)  # periodic Hann matches librosa
        _HANN_CACHE[n_fft] = win
    pad = n_fft // 2
    padded = np.pad(wav, (pad, pad), mode="constant")
    n_avail = (len(padded) - n_fft) // hop_length + 1
    if n_avail < 1:
        padded = np.pad(padded, (0, n_fft))
        n_avail = 1
    idx = np.arange(n_fft)[None, :] + (np.arange(n_avail) * hop_length)[:, None]
    frames = padded[idx] * win[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1)).T.astype(np.float32)  # (F, T)
    if mag.shape[1] < target_frames:
        mag = np.pad(mag, ((0, 0), (0, target_frames - mag.shape[1])), mode="edge")
    else:
        mag = mag[:, :target_frames]
    return mag


def _descriptors_from_mag(
    mag: np.ndarray,
    wav: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    target_frames: int,
) -> np.ndarray:
    """Compute 10 frame-aligned acoustic fault descriptors `(10, target_frames)` from precomputed STFT mag."""
    pwr = mag ** 2
    pwr_sum = np.sum(pwr, axis=0) + 1e-12
    fkey = (int(sample_rate), int(mag.shape[0]))
    freqs = _FREQ_CACHE.get(fkey)
    if freqs is None:
        freqs = np.linspace(0.0, 0.5 * float(sample_rate), mag.shape[0], dtype=np.float32)[:, None]
        _FREQ_CACHE[fkey] = freqs
    nyq = 0.5 * float(sample_rate)

    centroid = np.sum(freqs * pwr, axis=0) / pwr_sum
    centroid_n = np.clip(centroid / nyq, 0.0, 1.0)
    bw = np.sqrt(np.maximum(0.0, np.sum(((freqs - centroid[None, :]) ** 2) * pwr, axis=0) / pwr_sum))
    bw_n = np.clip(bw / nyq, 0.0, 1.0)

    cdf = np.cumsum(pwr, axis=0) / pwr_sum[None, :]
    roll_idx = np.argmax(cdf >= 0.85, axis=0)
    rolloff_n = np.clip(freqs[roll_idx, 0] / nyq, 0.0, 1.0)

    log_p = np.log(pwr + 1e-12)
    flatness = np.clip(np.exp(np.mean(log_p, axis=0)) / (np.mean(pwr, axis=0) + 1e-12), 0.0, 1.0)

    mag_norm = mag / (np.sqrt(np.sum(pwr, axis=0, keepdims=True)) + 1e-8)
    diff = np.maximum(0.0, np.diff(mag_norm, axis=1, prepend=mag_norm[:, :1]))
    flux = np.clip(np.sqrt(np.sum(diff ** 2, axis=0)), 0.0, 2.0)

    m_mu = np.mean(mag, axis=0, keepdims=True)
    m_std = np.std(mag, axis=0, keepdims=True) + 1e-6
    kurt = np.mean(((mag - m_mu) / m_std) ** 4, axis=0)
    kurt_n = np.clip(np.log1p(np.maximum(0.0, kurt)) / 5.0, 0.0, 2.0)

    f1d = freqs[:, 0]
    low_mask = (f1d >= 50.0) & (f1d < 400.0)
    mid_mask = (f1d >= 400.0) & (f1d < 2000.0)
    high_mask = f1d >= 2000.0
    e_low = np.clip(np.sum(pwr[low_mask], axis=0) / pwr_sum, 0.0, 1.0)
    e_mid = np.clip(np.sum(pwr[mid_mask], axis=0) / pwr_sum, 0.0, 1.0)
    e_high = np.clip(np.sum(pwr[high_mask], axis=0) / pwr_sum, 0.0, 1.0)

    pad = n_fft // 2
    padded = np.pad(wav, (pad, pad), mode="constant")
    n_avail = (len(padded) - n_fft) // hop_length + 1
    idx = np.arange(n_fft)[None, :] + (np.arange(min(n_avail, target_frames)) * hop_length)[:, None]
    frames = padded[idx]
    if frames.shape[0] < target_frames:
        frames = np.pad(frames, ((0, target_frames - frames.shape[0]), (0, 0)), mode="edge")
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-7
    frm_peak = np.max(np.abs(frames), axis=1)
    crest_n = np.clip((frm_peak / frm_rms) / 10.0, 0.0, 2.0)

    return np.stack(
        [centroid_n, bw_n, rolloff_n, flatness, flux, kurt_n, e_low, e_mid, e_high, crest_n],
        axis=0,
    ).astype(np.float32)


def _get_hp_sos(sample_rate: int, cutoff_hz: float) -> np.ndarray:
    key = (int(sample_rate), float(cutoff_hz))
    sos = _HP_SOS_CACHE.get(key)
    if sos is None:
        nyq = 0.5 * float(sample_rate)
        sos = butter(3, min(cutoff_hz / nyq, 0.45), btype="highpass", output="sos")
        _HP_SOS_CACHE[key] = sos
    return sos


def preprocess_mode2_waveform(
    signal: np.ndarray,
    orig_sr: int,
    target_sr: int = SAMPLE_RATE,
    target_samples: int = TARGET_SAMPLES,
    highpass_hz: float = 30.0,
    target_rms_db: float | None = -24.0,
    gate_rms_db: float = SILENCE_DB_THRESHOLD,
    max_gain_db: float = 30.0,
) -> tuple[np.ndarray, float]:
    """
    Canonical Mode 2 waveform preprocessing shared by training, evaluation, and live inference.

    Returns:
        (processed_clip_16k, raw_rms_db_after_hpf)
    """
    wav = prepare_audio_window(signal, orig_sr, target_sr, target_samples)
    wav = wav - float(np.mean(wav))
    if highpass_hz > 0.0 and wav.size >= 32:
        try:
            sos = _get_hp_sos(target_sr, highpass_hz)
            wav = sosfiltfilt(sos, wav).astype(np.float32)
        except Exception:
            pass

    raw_rms_db = compute_rms_dbfs(wav)
    if target_rms_db is not None and raw_rms_db >= gate_rms_db:
        gain_db = float(np.clip(target_rms_db - raw_rms_db, -18.0, max_gain_db))
        gain = float(10.0 ** (gain_db / 20.0))
        wav = np.clip(wav * gain, -0.99, 0.99).astype(np.float32)
    return wav, raw_rms_db


def _frame_spectral_descriptors(
    wav: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute 10 frame-aligned acoustic fault descriptors `(10, target_frames)` plus
    the linear STFT power magnitude `(n_fft//2+1, target_frames)` for downstream reuse.
    """
    stft = np.abs(librosa.stft(wav, n_fft=n_fft, hop_length=hop_length, center=True)).astype(np.float32)
    if stft.shape[1] < target_frames:
        stft = np.pad(stft, ((0, 0), (0, target_frames - stft.shape[1])), mode="edge")
    else:
        stft = stft[:, :target_frames]

    pwr = stft ** 2
    pwr_sum = np.sum(pwr, axis=0) + 1e-12
    freqs = np.linspace(0.0, 0.5 * float(sample_rate), stft.shape[0], dtype=np.float32)[:, None]
    nyq = 0.5 * float(sample_rate)

    # 1. Spectral centroid
    centroid = np.sum(freqs * pwr, axis=0) / pwr_sum
    centroid_n = np.clip(centroid / nyq, 0.0, 1.0)

    # 2. Spectral bandwidth
    bw = np.sqrt(np.maximum(0.0, np.sum(((freqs - centroid[None, :]) ** 2) * pwr, axis=0) / pwr_sum))
    bw_n = np.clip(bw / nyq, 0.0, 1.0)

    # 3. Spectral rolloff (85%)
    cdf = np.cumsum(pwr, axis=0) / pwr_sum[None, :]
    roll_idx = np.argmax(cdf >= 0.85, axis=0)
    rolloff_n = np.clip(freqs[roll_idx, 0] / nyq, 0.0, 1.0)

    # 4. Spectral flatness (geometric / arithmetic mean)
    log_p = np.log(pwr + 1e-12)
    flatness = np.clip(np.exp(np.mean(log_p, axis=0)) / (np.mean(pwr, axis=0) + 1e-12), 0.0, 1.0)

    # 5. Spectral flux (positive frame-to-frame normalized magnitude change -> impulsive faults)
    mag_norm = stft / (np.sqrt(np.sum(pwr, axis=0, keepdims=True)) + 1e-8)
    diff = np.maximum(0.0, np.diff(mag_norm, axis=1, prepend=mag_norm[:, :1]))
    flux = np.clip(np.sqrt(np.sum(diff ** 2, axis=0)), 0.0, 2.0)

    # 6. Spectral kurtosis (fourth standardized moment of magnitude distribution across frequency)
    m_mu = np.mean(stft, axis=0, keepdims=True)
    m_std = np.std(stft, axis=0, keepdims=True) + 1e-6
    kurt = np.mean(((stft - m_mu) / m_std) ** 4, axis=0)
    kurt_n = np.clip(np.log1p(np.maximum(0.0, kurt)) / 5.0, 0.0, 2.0)

    # 7-9. Frequency band energy ratios (low: 50-400 Hz, mid: 400-2000 Hz, high: 2000-8000 Hz)
    f1d = freqs[:, 0]
    low_mask = (f1d >= 50.0) & (f1d < 400.0)
    mid_mask = (f1d >= 400.0) & (f1d < 2000.0)
    high_mask = f1d >= 2000.0
    e_low = np.clip(np.sum(pwr[low_mask], axis=0) / pwr_sum, 0.0, 1.0)
    e_mid = np.clip(np.sum(pwr[mid_mask], axis=0) / pwr_sum, 0.0, 1.0)
    e_high = np.clip(np.sum(pwr[high_mask], axis=0) / pwr_sum, 0.0, 1.0)

    # 10. Frame RMS crest factor (captures clicking/rattling/cavitation spikes)
    frames = librosa.util.frame(
        np.pad(wav, (n_fft // 2, n_fft // 2), mode="constant"),
        frame_length=n_fft,
        hop_length=hop_length,
    )
    if frames.shape[1] < target_frames:
        frames = np.pad(frames, ((0, 0), (0, target_frames - frames.shape[1])), mode="edge")
    else:
        frames = frames[:, :target_frames]
    frm_rms = np.sqrt(np.mean(frames ** 2, axis=0)) + 1e-7
    frm_peak = np.max(np.abs(frames), axis=0)
    crest_n = np.clip((frm_peak / frm_rms) / 10.0, 0.0, 2.0)

    desc = np.stack(
        [centroid_n, bw_n, rolloff_n, flatness, flux, kurt_n, e_low, e_mid, e_high, crest_n],
        axis=0,
    ).astype(np.float32)
    return desc, pwr


def extract_mode2_features(
    clip_16k: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = MODE2_N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = MODE2_HOP_LENGTH,
    target_frames: int = MODE2_TARGET_FRAMES,
    include_descriptors: bool = True,
    per_clip_cmn: bool = False,
) -> np.ndarray:
    """
    Extract unified Mode 2 spectro-temporal feature tensor using a single vectorized STFT.

    Args:
        clip_16k: Preprocessed mono float32 waveform.
        include_descriptors: If True, returns `(2*n_mels + 10, target_frames)` = `(138, 62)`.
                             If False, returns `(2*n_mels, target_frames)` = `(128, 62)`.
        per_clip_cmn: If True, subtracts per-clip global Log-Mel mean for additional gain/EQ invariance.
    """
    mag = _fast_stft_mag(clip_16k, n_fft=n_fft, hop_length=hop_length, target_frames=target_frames)
    mel_fb = _get_mel_fb(sample_rate, n_fft, n_mels)
    mel_pwr = mel_fb @ (mag ** 2)
    log_mel = (10.0 * np.log10(np.maximum(mel_pwr, 1e-10))).astype(np.float32)

    if per_clip_cmn:
        log_mel = log_mel - float(np.mean(log_mel))

    delta = np.diff(log_mel, axis=1, prepend=log_mel[:, :1]).astype(np.float32)

    if not include_descriptors:
        return np.concatenate([log_mel, delta], axis=0).astype(np.float32)

    desc = _descriptors_from_mag(mag, clip_16k, sample_rate, n_fft, hop_length, target_frames)
    return np.concatenate([log_mel, delta, desc], axis=0).astype(np.float32)


def extract_mode2_summary_vector(
    clip_16k: np.ndarray,
    feat: np.ndarray | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Extract compact fixed-length acoustic summary vector `(84,)` for normal-baseline
    Mahalanobis distance & OOD (non-machinery) rejection:
      - Mean Log-Mel profile (64)
      - Mean of 10 frame spectral descriptors (10)
      - Std of 10 frame spectral descriptors (10) — captures impulsive/modulation anomalies!
    """
    if feat is None:
        feat = extract_mode2_features(clip_16k, sample_rate=sample_rate, include_descriptors=True)
    mel_mean = feat[:MODE2_N_MELS].mean(axis=1)
    if feat.shape[0] >= MODE2_IN_CHANNELS:
        desc = feat[MODE2_N_MELS * 2 : MODE2_IN_CHANNELS]
    else:
        desc, _ = _frame_spectral_descriptors(clip_16k, sample_rate, N_FFT, MODE2_HOP_LENGTH, MODE2_TARGET_FRAMES)
    return np.concatenate([mel_mean, desc.mean(axis=1), desc.std(axis=1)], axis=0).astype(np.float32)

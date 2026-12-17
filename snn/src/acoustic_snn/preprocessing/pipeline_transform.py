"""Unified audio -> MFCC -> normalization -> spike encoding path for training and inference."""

from dataclasses import dataclass
import librosa
import numpy as np
import torch

from acoustic_snn.utils.config import (
    CLIP_SECONDS,
    HOP_LENGTH,
    LIVE_STEPS_PER_FRAME,
    N_FFT,
    N_MFCC,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


@dataclass
class NormalizationStats:
    """Per-coefficient MFCC statistics fitted strictly on training data."""

    mean: np.ndarray  # shape (N_MFCC, 1)
    std: np.ndarray   # shape (N_MFCC, 1)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.reshape(-1).tolist(),
            "std": self.std.reshape(-1).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NormalizationStats":
        mean = np.asarray(data["mean"], dtype=np.float32).reshape(-1, 1)
        std = np.asarray(data["std"], dtype=np.float32).reshape(-1, 1)
        return cls(mean=mean, std=std)


def prepare_audio_window(
    signal: np.ndarray,
    orig_sr: int,
    target_sr: int = SAMPLE_RATE,
    target_samples: int = TARGET_SAMPLES,
) -> np.ndarray:
    """Convert any mono/multi-channel waveform to mono float32 of exact target_samples at target_sr."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim > 1:
        # Collapse channels by mean only when creating mono classification input.
        # Keep shape heuristic: (channels, samples) if axis 0 <= 16 and axis 0 < axis 1.
        if arr.shape[0] <= 16 and arr.shape[0] < arr.shape[1]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    if orig_sr != target_sr and len(arr) > 0:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
    if len(arr) < target_samples:
        arr = np.pad(arr, (0, target_samples - len(arr)))
    elif len(arr) > target_samples:
        arr = arr[:target_samples]
    return arr.astype(np.float32)


def compute_rms_dbfs(signal: np.ndarray) -> float:
    """Compute RMS loudness in dBFS for a float waveform in [-1, 1]."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(arr))))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def extract_mfcc_features(
    clip_16k: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Extract MFCC array of shape (n_mfcc, frames) — (13, 126) for 2 s @ 16 kHz."""
    mfcc = librosa.feature.mfcc(
        y=clip_16k,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    return mfcc.astype(np.float32)


def extract_log_mel_features(
    clip_16k: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = 64,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Extract log-Mel spectrogram of shape (n_mels, frames) using fixed dB reference."""
    mel = librosa.feature.melspectrogram(
        y=clip_16k,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=50.0,
        fmax=float(sample_rate) / 2.0,
    )
    return librosa.power_to_db(mel, ref=1.0).astype(np.float32)


def extract_log_mel_delta_features(
    clip_16k: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = 64,
    n_fft: int = N_FFT,
    hop_length: int = 512,
    target_frames: int = 62,
) -> np.ndarray:
    """
    Extract stacked `(2 * n_mels, target_frames)` log-Mel + temporal-delta features
    for SpikingConvClassifier training and live inference.
    """
    mel = extract_log_mel_features(
        clip_16k,
        sample_rate=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    if mel.shape[1] < target_frames:
        mel = np.pad(mel, ((0, 0), (0, target_frames - mel.shape[1])), mode="edge")
    else:
        mel = mel[:, :target_frames]
    delta = np.diff(mel, axis=1, prepend=mel[:, :1])
    return np.concatenate([mel, delta], axis=0).astype(np.float32)


def stack_context_frames(z_spec: np.ndarray, context_frames: int = 5) -> np.ndarray:
    """
    Stack sliding context windows over standardized (feat, T) array -> (T_valid, feat * context_frames).
    Matches DCASE anomalous sound detection temporal context framing.
    """
    feat, t_len = z_spec.shape
    half = context_frames // 2
    if t_len < context_frames:
        padded = np.pad(z_spec, ((0, 0), (0, context_frames - t_len)), mode="edge")
        return padded.T.reshape(1, -1).astype(np.float32)
    frames = []
    for t in range(half, t_len - half):
        frames.append(z_spec[:, t - half : t + half + 1].T.reshape(-1))
    return np.stack(frames, axis=0).astype(np.float32)


def fit_normalization_stats(train_mfccs: list[np.ndarray] | np.ndarray) -> NormalizationStats:
    """Fit per-MFCC-coefficient mean and std strictly across training-split MFCCs."""
    stacked = np.concatenate(list(train_mfccs), axis=1)  # (N_MFCC, total_frames)
    mean = stacked.mean(axis=1, keepdims=True).astype(np.float32)
    std = np.maximum(stacked.std(axis=1, keepdims=True), 1e-5).astype(np.float32)
    return NormalizationStats(mean=mean, std=std)


def normalize_mfcc(mfcc: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    """Z-score normalize using training stats, then squash smoothly to (0, 1) firing probabilities."""
    z = (mfcc - stats.mean) / stats.std
    z = np.clip(z, -8.0, 8.0)
    probs = 1.0 / (1.0 + np.exp(-z))
    return probs.astype(np.float32)


def encode_probs_to_spikes(
    probs: np.ndarray,
    steps_per_frame: int = LIVE_STEPS_PER_FRAME,
    rng: np.random.Generator | None = None,
    deterministic: bool = False,
) -> torch.Tensor:
    """
    Convert normalized MFCC probabilities (N_MFCC, T) to spike tensor (T * steps_per_frame, N_MFCC).
    When deterministic=True (recommended for repeatable inference), compares against a fixed
    phase threshold / quasi-periodic ramp rather than random draws, while training uses
    Bernoulli sampling.
    """
    p = np.clip(probs.T, 0.0, 1.0)  # (T, N_MFCC)
    t_frames, n_feat = p.shape
    if steps_per_frame == 1:
        if deterministic:
            # Deterministic thresholded rate representation at 1 step/frame:
            # keep soft probabilities or 0.5-threshold? SNN expects binary spikes {0, 1};
            # using a deterministic low-discrepancy ramp across time steps preserves rate!
            ramp = ((np.arange(t_frames)[:, None] * 0.61803398875 + np.arange(n_feat)[None, :] * 0.38196601125) % 1.0).astype(np.float32)
            spikes = (p > ramp).astype(np.float32)
        else:
            gen = rng if rng is not None else np.random.default_rng()
            spikes = (gen.random((t_frames, n_feat)) < p).astype(np.float32)
        return torch.from_numpy(spikes)

    if deterministic:
        # Sub-frame thresholds spaced across [0, 1)
        thresholds = ((np.arange(steps_per_frame) + 0.5) / steps_per_frame).reshape(1, steps_per_frame, 1)
        spikes = (p[:, None, :] >= thresholds).astype(np.float32)
    else:
        gen = rng if rng is not None else np.random.default_rng()
        draws = gen.random((t_frames, steps_per_frame, n_feat))
        spikes = (draws < p[:, None, :]).astype(np.float32)
    return torch.from_numpy(spikes.reshape(-1, n_feat))


def waveform_to_spikes(
    signal: np.ndarray,
    orig_sr: int,
    stats: NormalizationStats,
    steps_per_frame: int = LIVE_STEPS_PER_FRAME,
    rng: np.random.Generator | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, float, np.ndarray]:
    """Full unified path: raw audio -> 16 kHz 2 s clip -> MFCC -> normalized -> spike tensor."""
    clip = prepare_audio_window(signal, orig_sr, SAMPLE_RATE, TARGET_SAMPLES)
    db = compute_rms_dbfs(clip)
    mfcc = extract_mfcc_features(clip, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
    probs = normalize_mfcc(mfcc, stats)
    spikes = encode_probs_to_spikes(probs, steps_per_frame=steps_per_frame, rng=rng, deterministic=deterministic)
    return spikes, db, mfcc


def score_spike_outputs(
    spk_out: torch.Tensor,
    mem_out: torch.Tensor,
    rate_logit_scale: float = 3.5,
) -> torch.Tensor:
    """
    Convert SNN output spike train `(T, B, C)` and membrane trace `(T, B, C)` into
    uncalibrated class score distributions `(B, C)` using normalized mean spike rates
    `counts / T` rather than raw unnormalized spike counts (which saturate softmax to 1.0).
    """
    num_steps = max(int(spk_out.shape[0]), 1)
    counts = spk_out.sum(dim=0)  # (B, C)
    rates = counts / float(num_steps)
    # Bounded membrane tie-breaker helps break ties when spike counts match or are all zero
    mem_tie = 0.02 * torch.tanh(mem_out[-1])
    scaled_logits = (rates + mem_tie) * float(rate_logit_scale)
    return torch.softmax(scaled_logits, dim=-1)

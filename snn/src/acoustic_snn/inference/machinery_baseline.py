"""Mode 2 machine-specific normal acoustic baseline learning & anomaly scoring."""

from dataclasses import dataclass
import json
import pathlib
import time
import numpy as np
import torch
import torch.nn.functional as F

from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    compute_rms_dbfs,
    extract_log_mel_delta_features,
    prepare_audio_window,
    score_spike_outputs,
)
from acoustic_snn.utils.config import MACHINERY_BASELINE_DIR, N_FFT, SAMPLE_RATE, SILENCE_DB_THRESHOLD, TARGET_SAMPLES


def extract_spectral_descriptors(
    clip: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    mel_mean: np.ndarray | None = None,
) -> np.ndarray:
    """
    Extract lightweight spectral descriptor vector `(68,)` from a 16 kHz mono clip:
      - Mean normalized Log-Mel energy profile `(64,)`
      - 4 broadband shape metrics: `[centroid_norm, bandwidth_norm, flatness, crest_norm]`
    """
    if mel_mean is None:
        feat128 = extract_log_mel_delta_features(clip, sample_rate, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        mel_mean = feat128[:64].mean(axis=1).astype(np.float32)  # (64,)

    wav = np.asarray(clip, dtype=np.float32).reshape(-1)
    mag = np.abs(np.fft.rfft(wav * np.hanning(len(wav)).astype(np.float32))) + 1e-9
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / float(sample_rate)).astype(np.float32)
    pwr = mag ** 2
    pwr_sum = float(np.sum(pwr)) + 1e-12
    centroid = float(np.sum(freqs * pwr) / pwr_sum)
    bw = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * pwr) / pwr_sum))
    nyq = float(sample_rate) / 2.0

    # Geometric mean / arithmetic mean (spectral flatness)
    log_pwr = np.log(pwr + 1e-12)
    flatness = float(np.exp(np.mean(log_pwr)) / (np.mean(pwr) + 1e-12))
    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    crest_norm = min(1.0, (peak / rms) / 20.0)

    extra = np.asarray(
        [centroid / nyq, bw / nyq, float(np.clip(flatness, 0.0, 1.0)), crest_norm],
        dtype=np.float32,
    )
    return np.concatenate([mel_mean, extra], axis=0)


@dataclass
class BaselineScore:
    condition: str            # normal | abnormal | inactive | unknown
    anomaly_score: float      # calibrated/normalized [0, 1], 0.50 = baseline threshold
    threshold: float          # 0.50 decision point in normalized space
    raw_distance: float
    distance_threshold: float
    snn_abnormal_prob: float
    rms_db: float
    reason: str


class MachineryBaselineProfile:
    """
    Machine-specific normal acoustic baseline using `SpikingConvClassifier` `lif3` firing rates
    paired with broadband spectral descriptors for domain-robust anomaly detection.
    """

    def __init__(
        self,
        machine_type: str,
        mu_snn: np.ndarray,
        std_snn: np.ndarray,
        mu_spec: np.ndarray,
        std_spec: np.ndarray,
        dist_mean: float,
        dist_std: float,
        dist_threshold: float,
        normal_rms_p10: float,
        normal_rms_median: float,
        num_calibration_clips: int,
        machine_label: str | None = None,
        created_at: str = "",
        supervised_blend: float = 0.25,
    ):
        self.machine_type = machine_type
        self.mu_snn = np.asarray(mu_snn, dtype=np.float32)
        self.std_snn = np.maximum(np.asarray(std_snn, dtype=np.float32), 0.08)
        self.mu_spec = np.asarray(mu_spec, dtype=np.float32)
        self.std_spec = np.maximum(np.asarray(std_spec, dtype=np.float32), 0.35)
        self.dist_mean = float(dist_mean)
        self.dist_std = max(float(dist_std), 0.12)
        self.dist_threshold = float(dist_threshold)
        self.normal_rms_p10 = float(normal_rms_p10)
        self.normal_rms_median = float(normal_rms_median)
        self.num_calibration_clips = int(num_calibration_clips)
        self.machine_label = machine_label or machine_type
        self.created_at = created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.supervised_blend = float(supervised_blend)

    def raw_distance(self, snn_latent: np.ndarray, spec_vec: np.ndarray) -> float:
        d_snn = float(np.sqrt(np.mean(((snn_latent - self.mu_snn) / self.std_snn) ** 2)))
        num = float(np.dot(snn_latent, self.mu_snn))
        den = float(np.linalg.norm(snn_latent) * np.linalg.norm(self.mu_snn)) + 1e-8
        d_cos = max(0.0, 1.0 - num / den)
        d_spec = float(np.sqrt(np.mean(((spec_vec - self.mu_spec) / self.std_spec) ** 2)))
        return float(0.45 * d_snn + 0.35 * d_spec + 0.20 * (6.0 * d_cos))

    def score_window(
        self,
        snn_latent: np.ndarray,
        spec_vec: np.ndarray,
        snn_abn_prob: float,
        rms_db: float,
        inactive_margin_db: float = 16.0,
        uncertain_half_band: float = 0.04,
    ) -> BaselineScore:
        inactive_gate = max(SILENCE_DB_THRESHOLD, self.normal_rms_p10 - inactive_margin_db)
        if rms_db < inactive_gate:
            return BaselineScore(
                condition="inactive",
                anomaly_score=0.0,
                threshold=0.50,
                raw_distance=0.0,
                distance_threshold=self.dist_threshold,
                snn_abnormal_prob=snn_abn_prob,
                rms_db=rms_db,
                reason=f"Machine signal {rms_db:.1f} dBFS below normal baseline floor ({inactive_gate:.1f} dBFS).",
            )

        dist = self.raw_distance(snn_latent, spec_vec)
        # Logistic mapping centered at dist_threshold -> anomaly_score == 0.50 at threshold
        z = (dist - self.dist_threshold) / max(self.dist_std * 1.15, 0.20)
        dist_score = float(1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0))))
        w_sup = float(np.clip(self.supervised_blend, 0.0, 0.6))
        combined = (1.0 - w_sup) * dist_score + w_sup * float(snn_abn_prob)

        if abs(combined - 0.50) <= uncertain_half_band and self.num_calibration_clips < 12:
            cond = "unknown"
            reason = f"Borderline anomaly score ({combined:.2f} near 0.50) with compact calibration ({self.num_calibration_clips} clips)."
        elif combined >= 0.50:
            cond = "abnormal"
            reason = f"Baseline deviation dist={dist:.2f} > thr={self.dist_threshold:.2f} (score={combined:.2f})."
        else:
            cond = "normal"
            reason = f"Matches calibrated {self.machine_type} baseline (dist={dist:.2f} <= thr={self.dist_threshold:.2f})."

        return BaselineScore(
            condition=cond,
            anomaly_score=round(combined, 4),
            threshold=0.50,
            raw_distance=round(dist, 4),
            distance_threshold=round(self.dist_threshold, 4),
            snn_abnormal_prob=round(float(snn_abn_prob), 4),
            rms_db=round(rms_db, 2),
            reason=reason,
        )

    def to_dict(self) -> dict:
        return {
            "machine_type": self.machine_type,
            "machine_label": self.machine_label,
            "created_at": self.created_at,
            "num_calibration_clips": self.num_calibration_clips,
            "normal_rms_p10": round(self.normal_rms_p10, 3),
            "normal_rms_median": round(self.normal_rms_median, 3),
            "dist_mean": round(self.dist_mean, 5),
            "dist_std": round(self.dist_std, 5),
            "dist_threshold": round(self.dist_threshold, 5),
            "supervised_blend": round(self.supervised_blend, 4),
            "mu_snn": np.round(self.mu_snn, 6).tolist(),
            "std_snn": np.round(self.std_snn, 6).tolist(),
            "mu_spec": np.round(self.mu_spec, 6).tolist(),
            "std_spec": np.round(self.std_spec, 6).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MachineryBaselineProfile":
        return cls(
            machine_type=str(data["machine_type"]),
            machine_label=str(data.get("machine_label", data["machine_type"])),
            created_at=str(data.get("created_at", "")),
            num_calibration_clips=int(data["num_calibration_clips"]),
            normal_rms_p10=float(data["normal_rms_p10"]),
            normal_rms_median=float(data["normal_rms_median"]),
            dist_mean=float(data["dist_mean"]),
            dist_std=float(data["dist_std"]),
            dist_threshold=float(data["dist_threshold"]),
            supervised_blend=float(data.get("supervised_blend", 0.25)),
            mu_snn=np.asarray(data["mu_snn"], dtype=np.float32),
            std_snn=np.asarray(data["std_snn"], dtype=np.float32),
            mu_spec=np.asarray(data["mu_spec"], dtype=np.float32),
            std_spec=np.asarray(data["std_spec"], dtype=np.float32),
        )

    def save(self, root_dir: pathlib.Path = MACHINERY_BASELINE_DIR) -> pathlib.Path:
        out_dir = root_dir / self.machine_type
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "baseline.json"
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path


def extract_machinery_features_and_prob(
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    clip_16k: np.ndarray,
    rate_scale: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run SNN latent extraction + spectral descriptor extraction on one 2s 16 kHz window."""
    wav = prepare_audio_window(clip_16k, SAMPLE_RATE, SAMPLE_RATE, TARGET_SAMPLES)
    rms_db = compute_rms_dbfs(wav)
    feat = extract_log_mel_delta_features(wav, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
    z = np.clip((feat - stats.mean) / stats.std, -8.0, 8.0).astype(np.float32)
    xb = torch.from_numpy(z[None, :, :])
    with torch.no_grad():
        spk_out, mem_out, latent = net.forward_with_latent(xb)
        probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_scale)[0].cpu().numpy()
        lat_np = latent[0].cpu().numpy().astype(np.float32)
    spec_vec = extract_spectral_descriptors(wav, SAMPLE_RATE, mel_mean=feat[:64].mean(axis=1).astype(np.float32))
    return lat_np, spec_vec, float(probs[1]), rms_db


def extract_machinery_batch(
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    clips_16k: list[np.ndarray],
    rate_scale: float = 4.0,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched SNN latent + spectral descriptor extraction across a list of 16 kHz clips."""
    n = len(clips_16k)
    z_list = []
    spec_list = []
    rms_arr = np.zeros(n, dtype=np.float32)
    for i, c in enumerate(clips_16k):
        wav = prepare_audio_window(c, SAMPLE_RATE, SAMPLE_RATE, TARGET_SAMPLES)
        rms_arr[i] = compute_rms_dbfs(wav)
        feat = extract_log_mel_delta_features(wav, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        z_list.append(np.clip((feat - stats.mean) / stats.std, -8.0, 8.0).astype(np.float32))
        spec_list.append(extract_spectral_descriptors(wav, SAMPLE_RATE, mel_mean=feat[:64].mean(axis=1).astype(np.float32)))

    z_tensor = torch.from_numpy(np.stack(z_list, axis=0))
    lat_out = []
    p_abn_out = []
    net.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = z_tensor[start : start + batch_size]
            spk_out, mem_out, latent = net.forward_with_latent(xb)
            probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_scale).cpu().numpy()
            lat_out.append(latent.cpu().numpy().astype(np.float32))
            p_abn_out.append(probs[:, 1].astype(np.float32))

    return np.concatenate(lat_out, axis=0), np.stack(spec_list, axis=0), np.concatenate(p_abn_out, axis=0), rms_arr


def fit_normal_baseline(
    machine_type: str,
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    normal_clips: list[np.ndarray],
    rate_scale: float = 4.0,
    k_sigma: float = 2.6,
    supervised_blend: float = 0.20,
    machine_label: str | None = None,
) -> MachineryBaselineProfile:
    """Fit a normal-only machine baseline profile with leave-one-out distance threshold calibration."""
    if len(normal_clips) < 2:
        raise ValueError("Need at least 2 normal calibration windows to fit baseline statistics.")

    lat_arr, spec_arr, _, rms_arr = extract_machinery_batch(net, stats, normal_clips, rate_scale=rate_scale)

    mu_snn = lat_arr.mean(axis=0)
    std_snn = np.maximum(lat_arr.std(axis=0), 0.10)
    mu_spec = spec_arr.mean(axis=0)
    std_spec = np.maximum(spec_arr.std(axis=0), 0.45)

    # Leave-one-out normal distance distribution so threshold isn't optimistic on small N
    n = len(normal_clips)
    loo_dists = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        m_snn = lat_arr[mask].mean(axis=0)
        s_snn = np.maximum(lat_arr[mask].std(axis=0), 0.10) if n > 2 else std_snn
        m_spc = spec_arr[mask].mean(axis=0)
        s_spc = np.maximum(spec_arr[mask].std(axis=0), 0.45) if n > 2 else std_spec

        d_snn = float(np.sqrt(np.mean(((lat_arr[i] - m_snn) / s_snn) ** 2)))
        num = float(np.dot(lat_arr[i], m_snn))
        den = float(np.linalg.norm(lat_arr[i]) * np.linalg.norm(m_snn)) + 1e-8
        d_cos = max(0.0, 1.0 - num / den)
        d_spec = float(np.sqrt(np.mean(((spec_arr[i] - m_spc) / s_spc) ** 2)))
        loo_dists.append(0.45 * d_snn + 0.35 * d_spec + 0.20 * (6.0 * d_cos))

    d_arr = np.asarray(loo_dists, dtype=np.float32)
    d_mean = float(np.mean(d_arr))
    d_std = max(float(np.std(d_arr)), 0.14)
    # Conservative threshold above LOO p90 / mean + k_sigma*std to minimize false alarms on normal runs
    d_thr = max(float(np.percentile(d_arr, 90)) + 0.35, d_mean + k_sigma * d_std)

    return MachineryBaselineProfile(
        machine_type=machine_type,
        mu_snn=mu_snn,
        std_snn=std_snn,
        mu_spec=mu_spec,
        std_spec=std_spec,
        dist_mean=d_mean,
        dist_std=d_std,
        dist_threshold=d_thr,
        normal_rms_p10=float(np.percentile(rms_arr, 10)),
        normal_rms_median=float(np.median(rms_arr)),
        num_calibration_clips=n,
        machine_label=machine_label,
        supervised_blend=supervised_blend,
    )

"""Tests for 4-ch delay-and-sum beamforming, Hybrid YAMNet+SNN fusion constraints, and Mode 2 baselines."""

import pathlib
import sys
import unittest
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.inference.machinery_baseline import fit_normal_baseline, extract_machinery_features_and_prob
from acoustic_snn.networks.hybrid_classifier import (
    HybridSnnYamnetClassifier,
    SpikingSemanticFusion,
    normalize_active_waveform_rms,
)
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier, SpikingSpectroTemporalSNN
from acoustic_snn.localization.array_360 import ArrayLocalizer360
from acoustic_snn.preprocessing.pipeline_transform import NormalizationStats, compute_rms_dbfs, extract_log_mel_delta_features
from acoustic_snn.utils.config import ARRAY_MIC_COORDS_M, SAMPLE_RATE, SPEED_OF_SOUND, TARGET_SAMPLES


def _simulate_4ch_wave(azimuth_deg: float, freq_hz: float = 2000.0, sr: int = SAMPLE_RATE, sec: float = 0.5) -> np.ndarray:
    """Simulate a monochromatic plane/far-field wave hitting the 4-mic rectangular array."""
    n = int(sr * sec)
    t_base = np.arange(n, dtype=np.float64) / float(sr)
    rad = np.deg2rad(azimuth_deg)
    u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
    coords = np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64)
    chans = []
    for k in range(4):
        tau_k = -float(coords[k] @ u) / SPEED_OF_SOUND
        sig_k = 0.35 * np.sin(2.0 * np.pi * freq_hz * (t_base - tau_k))
        chans.append(sig_k)
    return np.stack(chans, axis=1).astype(np.float32)


class TestHybridAndBeamform(unittest.TestCase):
    def test_beamform_eliminates_high_freq_comb_cancellation(self):
        # At 2018 Hz and 90 deg across 8.5 cm spacing, half-wavelength is ~8.5 cm -> opposite phases cancel in unaligned sum!
        mc = _simulate_4ch_wave(azimuth_deg=90.0, freq_hz=2018.0, sr=SAMPLE_RATE, sec=0.5)
        unaligned_rms = float(np.sqrt(np.mean(np.mean(mc, axis=1) ** 2)))
        single_mic_rms = float(np.sqrt(np.mean(mc[:, 0] ** 2)))

        loc = ArrayLocalizer360()
        est = loc.localize(mc, SAMPLE_RATE)
        bf = loc.beamform_mono(
            mc,
            SAMPLE_RATE,
            azimuth_deg=est.azimuth_deg if est.azimuth_deg is not None else 90.0,
            confidence=max(est.confidence, 0.5),
            range_m=None,
        )
        bf_rms = float(np.sqrt(np.mean(bf ** 2)))

        self.assertLess(unaligned_rms, 0.25 * single_mic_rms)
        self.assertGreater(bf_rms, 0.90 * single_mic_rms)

    def test_beamform_fallback_picks_cleanest_channel_when_unlocalized(self):
        rng = np.random.default_rng(11)
        mc = rng.standard_normal((8000, 4)).astype(np.float32) * 0.002
        t = np.arange(8000, dtype=np.float32) / float(SAMPLE_RATE)
        mc[:, 2] += 0.20 * np.sin(2 * np.pi * 1200.0 * t)
        loc = ArrayLocalizer360()
        mono = loc.beamform_mono(mc, SAMPLE_RATE, azimuth_deg=None, confidence=0.0)
        self.assertAlmostEqual(float(np.sqrt(np.mean(mono ** 2))), float(np.sqrt(np.mean(mc[:, 2] ** 2))), delta=0.01)

    def test_agc_preserves_silence_and_lifts_quiet_signal(self):
        t = np.arange(TARGET_SAMPLES, dtype=np.float32) / float(SAMPLE_RATE)
        silent = 1e-4 * np.sin(2 * np.pi * 1000.0 * t)  # ~-83 dBFS
        quiet_alarm = 0.01 * np.sin(2 * np.pi * 2400.0 * t)  # ~-43 dBFS

        silent_out = normalize_active_waveform_rms(silent)
        self.assertLess(compute_rms_dbfs(silent_out), -54.0)

        lifted_out = normalize_active_waveform_rms(quiet_alarm)
        self.assertGreater(compute_rms_dbfs(lifted_out), -26.0)

    def test_hybrid_fusion_enforces_meaningful_snn_contribution(self):
        snn = SpikingSpectroTemporalSNN(n_mels=64, base_channels=16, output_size=3, beta=0.85)
        fusion = SpikingSemanticFusion(lif_hidden_dim=snn.lif_hidden, emb_dim=1024, group_dim=9, output_size=3)
        hybrid = HybridSnnYamnetClassifier(snn=snn, fusion=fusion)
        hybrid.eval()

        x_snn = torch.randn(2, 128, 62)
        ym_emb = torch.randn(2, 1024)
        ym_grp = torch.rand(2, 9)
        with torch.no_grad():
            res = hybrid.forward_from_inputs(x_snn, ym_emb, ym_grp)

        self.assertEqual(res.calibrated_probs.shape, (2, 3))
        self.assertTrue(torch.all((res.alpha_snn >= 0.249) & (res.alpha_snn <= 0.801)).item())
        self.assertIsNotNone(res.snn_spk_out)

    def test_machinery_baseline_distinguishes_inactive_normal_and_abnormal(self):
        torch.manual_seed(0)
        net = SpikingConvClassifier(in_channels=128, hidden_channels=32, output_size=2, beta=0.85)
        net.eval()
        t = np.arange(TARGET_SAMPLES, dtype=np.float32) / float(SAMPLE_RATE)
        rng = np.random.default_rng(3)

        norm_clips = [
            (0.08 * np.sin(2 * np.pi * 240.0 * t) + 0.01 * rng.standard_normal(TARGET_SAMPLES)).astype(np.float32)
            for _ in range(6)
        ]
        feats = [extract_log_mel_delta_features(c, SAMPLE_RATE, n_mels=64, n_fft=1024, hop_length=512, target_frames=62) for c in norm_clips]
        arr = np.concatenate(feats, axis=1)
        stats = NormalizationStats(
            mean=arr.mean(axis=1, keepdims=True).astype(np.float32),
            std=np.maximum(arr.std(axis=1, keepdims=True), 1e-4).astype(np.float32),
        )
        profile = fit_normal_baseline("fan", net, stats, norm_clips, k_sigma=2.3, supervised_blend=0.15)

        silent = (rng.standard_normal(TARGET_SAMPLES) * 2e-4).astype(np.float32)
        lat_i, sp_i, p_i, rms_i = extract_machinery_features_and_prob(net, stats, silent)
        self.assertEqual(profile.score_window(lat_i, sp_i, p_i, rms_i).condition, "inactive")

        norm_probe = (0.08 * np.sin(2 * np.pi * 240.0 * t) + 0.01 * rng.standard_normal(TARGET_SAMPLES)).astype(np.float32)
        lat_n, sp_n, p_n, rms_n = extract_machinery_features_and_prob(net, stats, norm_probe)
        self.assertEqual(profile.score_window(lat_n, sp_n, p_n, rms_n, uncertain_half_band=0.0).condition, "normal")

        abn_probe = (0.08 * np.sin(2 * np.pi * 3400.0 * t) + 0.04 * np.sin(2 * np.pi * 5100.0 * t)).astype(np.float32)
        lat_a, sp_a, p_a, rms_a = extract_machinery_features_and_prob(net, stats, abn_probe)
        self.assertEqual(profile.score_window(lat_a, sp_a, p_a, rms_a, uncertain_half_band=0.0).condition, "abnormal")


if __name__ == "__main__":
    unittest.main()

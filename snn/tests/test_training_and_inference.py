"""Tests for source-group split isolation, preprocessing consistency, model save/reload, and incompatibility handling."""

import json
import pathlib
import shutil
import tempfile
import unittest
import numpy as np
import soundfile as sf
import torch

from acoustic_snn.datasets.manifest_dataset import (
    AcousticSpikeDataset,
    collate_time_first,
    compute_source_group_key,
    split_rows_by_source_group,
)
from acoustic_snn.inference.predictor import EventPredictor
from acoustic_snn.networks.lif_model import LIFClassifier
from acoustic_snn.networks.machinery_ae import MachineryAnomalyAutoencoder
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import (
    extract_log_mel_delta_features,
    fit_normalization_stats,
    prepare_audio_window,
    score_spike_outputs,
    waveform_to_spikes,
)
from acoustic_snn.utils.config import (
    BETA,
    EVENT_CLASS_NAMES,
    HOP_LENGTH,
    LIVE_STEPS_PER_FRAME,
    MACHINERY_CLASS_NAMES,
    N_FFT,
    N_MFCC,
    PRIORITY_CLASS_NAMES,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def _write_tone(path: pathlib.Path, freq: float, amp: float = 0.25, sr: int = SAMPLE_RATE, sec: float = 2.0) -> None:
    t = np.linspace(0, sec, int(sr * sec), endpoint=False)
    y = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr)


class TestSourceGroupSplitAndPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_pipe_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_source_group_split_never_leaks(self):
        rows = []
        for cls in ("alarm", "siren"):
            for grp_idx in range(6):
                for clip_idx in range(3):
                    rows.append({
                        "clip_id": f"{cls}_{grp_idx}_{clip_idx}",
                        "project_label": cls,
                        "source_group": f"{cls}_rec_{grp_idx}",
                        "source_hash": f"hash_{cls}_{grp_idx}",
                    })
        tr, va, te = split_rows_by_source_group(rows, 0.6, 0.2, 0.2, seed=42)
        g_tr = {compute_source_group_key(r) for r in tr}
        g_va = {compute_source_group_key(r) for r in va}
        g_te = {compute_source_group_key(r) for r in te}
        self.assertEqual(len(g_tr & g_va), 0)
        self.assertEqual(len(g_tr & g_te), 0)
        self.assertEqual(len(g_va & g_te), 0)
        self.assertEqual(len(tr) + len(va) + len(te), len(rows))

    def test_insufficient_sources_raises(self):
        rows = [
            {"clip_id": "a1", "project_label": "alarm", "source_group": "only_one"},
            {"clip_id": "a2", "project_label": "alarm", "source_group": "only_one"},
        ]
        with self.assertRaises(ValueError):
            split_rows_by_source_group(rows)

    def test_training_and_inference_preprocessing_consistent(self):
        wav = self.tmp / "dataset" / "processed" / "alarm" / "tone.wav"
        _write_tone(wav, 880.0)
        rows = [{"clip_id": "c1", "clip_filename": "tone.wav", "clip_relpath": str(wav.relative_to(self.tmp)), "project_label": "alarm"}]
        ds = AcousticSpikeDataset(
            rows,
            class_names=EVENT_CLASS_NAMES,
            steps_per_frame=LIVE_STEPS_PER_FRAME,
            deterministic=True,
            project_root=self.tmp,
        )
        ds_spikes, lbl = ds[0]
        self.assertEqual(lbl, EVENT_CLASS_NAMES.index("alarm"))
        self.assertEqual(tuple(ds_spikes.shape), (126, N_MFCC))

        sig, sr = sf.read(str(wav), dtype="float32")
        inf_spikes, db, _ = waveform_to_spikes(sig, int(sr), ds.norm_stats, steps_per_frame=LIVE_STEPS_PER_FRAME, deterministic=True)
        self.assertTrue(torch.equal(ds_spikes, inf_spikes))
        self.assertGreater(db, -30.0)

        x_batch, y_batch = collate_time_first([ds[0], ds[0]])
        self.assertEqual(tuple(x_batch.shape), (126, 2, N_MFCC))
        self.assertEqual(tuple(y_batch.shape), (2,))


class TestModelSaveReloadAndErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_model_test_"))
        self.event_dir = self.tmp / "event_snn"
        self.mach_dir = self.tmp / "machinery"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_missing_model_reports_not_ready(self):
        pred = EventPredictor(self.event_dir, self.mach_dir)
        self.assertFalse(pred.is_ready)
        t = np.linspace(0, 2.0, TARGET_SAMPLES, endpoint=False)
        sig = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        res = pred.predict_window(sig, SAMPLE_RATE)
        self.assertFalse(res.model_ready)
        self.assertIsNone(res.category)
        self.assertGreater(res.rms_db, -30.0)

    def test_incompatible_model_rejected(self):
        self.event_dir.mkdir(parents=True)
        model = LIFClassifier(N_MFCC, 32, len(EVENT_CLASS_NAMES), BETA)
        torch.save(model.state_dict(), self.event_dir / "weights.pt")
        bad_meta = {
            "class_names": EVENT_CLASS_NAMES,
            "preprocessing": {"sample_rate": 22050, "n_mfcc": N_MFCC, "n_fft": N_FFT, "hop_length": HOP_LENGTH},
            "model_config": {"input_size": N_MFCC, "hidden_size": 32, "output_size": len(EVENT_CLASS_NAMES), "beta": BETA},
            "normalization": {"mean": [0.0] * N_MFCC, "std": [1.0] * N_MFCC},
        }
        (self.event_dir / "metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
        pred = EventPredictor(self.event_dir, self.mach_dir)
        self.assertFalse(pred.is_ready)
        self.assertIn("Incompatible", pred.model_error or "")

    def test_legacy_five_class_impact_checkpoint_rejected(self):
        legacy_dir = self.tmp / "legacy_5cls"
        legacy_dir.mkdir(parents=True)
        legacy_classes = ["alarm", "siren", "machinery", "impact", "background"]
        model = LIFClassifier(N_MFCC, 32, 5, BETA)
        torch.save(model.state_dict(), legacy_dir / "weights.pt")
        legacy_meta = {
            "class_names": legacy_classes,
            "preprocessing": {"sample_rate": SAMPLE_RATE, "n_mfcc": N_MFCC, "n_fft": N_FFT, "hop_length": HOP_LENGTH},
            "model_config": {"input_size": N_MFCC, "hidden_size": 32, "output_size": 5, "beta": BETA},
            "normalization": {"mean": [0.0] * N_MFCC, "std": [1.0] * N_MFCC},
        }
        (legacy_dir / "metadata.json").write_text(json.dumps(legacy_meta), encoding="utf-8")
        pred = EventPredictor(legacy_dir, self.mach_dir)
        self.assertFalse(pred.is_ready)
        self.assertIn("impact", (pred.model_error or "").lower())

    def test_save_reload_and_silence_and_machinery_scoring(self):
        self.event_dir.mkdir(parents=True)
        model = LIFClassifier(N_MFCC, 32, len(EVENT_CLASS_NAMES), BETA)
        # Train one quick step on synthetic batch to verify gradient flow
        x = torch.rand(20, 4, N_MFCC)
        y = torch.tensor([0, 1, 2, 3])
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        spk_out, mem_out = model(x)
        loss = torch.nn.CrossEntropyLoss()(spk_out.sum(dim=0) + mem_out[-1], y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        torch.save(model.state_dict(), self.event_dir / "weights.pt")
        stats = fit_normalization_stats([np.zeros((N_MFCC, 20), dtype=np.float32)])
        meta = {
            "class_names": EVENT_CLASS_NAMES,
            "preprocessing": {
                "sample_rate": SAMPLE_RATE,
                "n_mfcc": N_MFCC,
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "steps_per_frame": LIVE_STEPS_PER_FRAME,
            },
            "model_config": {"input_size": N_MFCC, "hidden_size": 32, "output_size": len(EVENT_CLASS_NAMES), "beta": BETA},
            "normalization": stats.to_dict(),
        }
        (self.event_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        # Also save a minimal machinery AE
        fan_dir = self.mach_dir / "fan"
        fan_dir.mkdir(parents=True)
        ae = MachineryAnomalyAutoencoder(N_MFCC, 6)
        torch.save(ae.state_dict(), fan_dir / "weights.pt")
        fan_meta = {
            "machine_type": "fan",
            "threshold": 100.0,
            "preprocessing": {"sample_rate": SAMPLE_RATE, "n_mfcc": N_MFCC},
            "model_config": {"input_dim": N_MFCC, "latent_dim": 6},
            "normalization": stats.to_dict(),
        }
        (fan_dir / "metadata.json").write_text(json.dumps(fan_meta), encoding="utf-8")

        pred = EventPredictor(self.event_dir, self.mach_dir)
        self.assertTrue(pred.is_ready)
        self.assertEqual(pred.supported_machine_types, ["fan"])

        # Silence returns silence without invoking SNN emergency
        quiet = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        res_q = pred.predict_window(quiet, SAMPLE_RATE)
        self.assertEqual(res_q.category, "silence")
        self.assertFalse(res_q.scores_calibrated)

    def test_rate_normalized_scoring_avoids_100_percent_saturation(self):
        # Simulate modest 126-step spike counts like real SNN output [44, 22, 31, 0, 55]
        spk = torch.zeros((126, 1, 5), dtype=torch.float32)
        counts = [44, 22, 31, 0, 55]
        for c_idx, n in enumerate(counts):
            spk[:n, 0, c_idx] = 1.0
        mem = torch.zeros((126, 1, 5), dtype=torch.float32)
        probs = score_spike_outputs(spk, mem, rate_logit_scale=3.7).squeeze(0)
        self.assertLess(float(probs.max().item()), 0.80)
        self.assertEqual(int(probs.argmax().item()), 4)
        self.assertAlmostEqual(float(probs.sum().item()), 1.0, places=5)

    def test_spiking_conv_mode1_and_direct_mode2_machine_inference(self):
        self.event_dir.mkdir(parents=True)
        torch.manual_seed(7)
        m1 = SpikingConvClassifier(in_channels=128, hidden_channels=16, output_size=3, beta=0.85)
        torch.save(m1.state_dict(), self.event_dir / "weights.pt")
        stats = fit_normalization_stats([np.zeros((128, 62), dtype=np.float32)])
        (self.event_dir / "metadata.json").write_text(
            json.dumps({
                "mode": "alarm_siren",
                "is_genuine_snn": True,
                "class_names": PRIORITY_CLASS_NAMES,
                "preprocessing": {"feature_type": "log_mel_delta", "sample_rate": SAMPLE_RATE, "n_mels": 64, "n_fft": N_FFT, "hop_length": 512, "target_frames": 62},
                "model_config": {"architecture": "SpikingConvClassifier", "in_channels": 128, "hidden_channels": 16, "output_size": 3, "beta": 0.85},
                "normalization": stats.to_dict(),
                "decision_thresholds": {"rate_logit_scale": 4.0, "unknown_confidence_threshold": 0.35, "unknown_margin_threshold": 0.05},
            }),
            encoding="utf-8",
        )

        pump_dir = self.mach_dir / "pump"
        pump_dir.mkdir(parents=True)
        m2 = SpikingConvClassifier(in_channels=128, hidden_channels=16, output_size=2, beta=0.85)
        torch.save(m2.state_dict(), pump_dir / "weights.pt")
        (pump_dir / "metadata.json").write_text(
            json.dumps({
                "mode": "machine",
                "machine_type": "pump",
                "profile_status": "validated",
                "is_genuine_snn": True,
                "class_names": MACHINERY_CLASS_NAMES,
                "threshold": 0.5,
                "preprocessing": {"feature_type": "log_mel_delta", "sample_rate": SAMPLE_RATE, "n_mels": 64, "n_fft": N_FFT, "hop_length": 512, "target_frames": 62},
                "model_config": {"architecture": "SpikingConvClassifier", "in_channels": 128, "hidden_channels": 16, "output_size": 2, "beta": 0.85},
                "normalization": stats.to_dict(),
                "decision_thresholds": {"rate_logit_scale": 4.0},
            }),
            encoding="utf-8",
        )

        pred = EventPredictor(self.event_dir, self.mach_dir)
        self.assertTrue(pred.is_ready)
        self.assertEqual(pred.event_class_names, PRIORITY_CLASS_NAMES)
        self.assertEqual(pred.supported_machine_types, ["pump"])

        t = np.linspace(0, 2.0, TARGET_SAMPLES, endpoint=False)
        sig = (0.2 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)

        res1 = pred.predict_window(sig, SAMPLE_RATE, monitoring_mode="alarm_siren")
        self.assertTrue(res1.model_ready)
        self.assertIn(res1.category, {"alarm", "siren", "background", "unknown"})
        self.assertIsNotNone(res1.spike_rate_hz)

        # Mode 2 directly runs machinery SNN without gating on Mode 1 event class
        res2 = pred.predict_window(sig, SAMPLE_RATE, machine_type="pump", monitoring_mode="machine")
        self.assertTrue(res2.model_ready)
        self.assertEqual(res2.category, "machinery")
        self.assertIn(res2.machine_condition, {"normal", "abnormal"})
        self.assertFalse(res2.scores_calibrated)

        # Unsupported machine refuses normal/abnormal classification
        res_bad = pred.predict_window(sig, SAMPLE_RATE, machine_type="turbine", monitoring_mode="machine")
        self.assertFalse(res_bad.model_ready)
        self.assertEqual(res_bad.machine_condition, "unavailable")


if __name__ == "__main__":
    unittest.main()

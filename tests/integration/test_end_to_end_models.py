"""End-to-end integration tests exercising trained Event SNN + Log-Mel machinery models and WebSocket telemetry."""

import json
import socket
import threading
import time
import unittest
import numpy as np
import requests
import soundfile as sf
import uvicorn
from websockets.sync.client import connect as ws_connect

from acoustic_snn.datasets.manifest_dataset import (
    load_manifest_rows,
    split_rows_by_source_group,
)
from acoustic_snn.inference.predictor import EventPredictor
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import extract_log_mel_delta_features
from acoustic_snn.utils.config import (
    EVENT_CLASS_NAMES,
    MACHINERY_MANIFEST_PATH,
    MODE1_MANIFEST_PATH,
    N_FFT,
    PRIORITY_CLASS_NAMES,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)
from backend.app.config import BackendConfig
from backend.app.devices.transports.file_stream import FileAudioTransport
from backend.app.main import create_app
from backend.app.services.monitor import AcousticMonitorService


def _load_clip_mono(rel_path: str) -> np.ndarray:
    audio, sr = sf.read(PROJECT_ROOT / rel_path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1)
    if len(mono) < TARGET_SAMPLES:
        mono = np.pad(mono, (0, TARGET_SAMPLES - len(mono)))
    return mono[:TARGET_SAMPLES]


class TestEndToEndTrainedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = EventPredictor()

    def test_trained_event_and_machinery_models_load(self):
        self.assertTrue(self.predictor.is_ready, msg=self.predictor.model_error)
        self.assertEqual(self.predictor.event_class_names, PRIORITY_CLASS_NAMES)
        self.assertNotIn("impact", self.predictor.event_class_names)
        self.assertEqual(len(self.predictor.event_class_names), 3)
        self.assertIn("fan", self.predictor.supported_machine_types)
        self.assertIn("pump", self.predictor.supported_machine_types)

    def test_unfamiliar_and_archived_sounds_never_emit_retired_impact_category(self):
        rng = np.random.default_rng(123)
        white_noise = (0.04 * rng.normal(0.0, 1.0, TARGET_SAMPLES)).astype(np.float32)
        res_noise = self.predictor.predict_window(white_noise, SAMPLE_RATE)
        self.assertNotEqual(res_noise.category, "impact")
        self.assertIn(res_noise.category, {"alarm", "siren", "machinery", "background", "unknown", "silence"})
        self.assertEqual(res_noise.scores_calibrated, self.predictor.scores_calibrated)
        self.assertNotIn("impact", res_noise.class_scores)

        # Brief impulse click in quiet room should also only map within 4-class/decision states
        imp_wav = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        imp_wav[16000:16200] = 0.6
        res_imp = self.predictor.predict_window(imp_wav, SAMPLE_RATE)
        self.assertNotEqual(res_imp.category, "impact")
        self.assertIn(res_imp.category, {"alarm", "siren", "machinery", "background", "unknown", "silence"})

    def test_predictor_handles_silence_unsupported_machine_and_real_clips(self):
        # 1. Pure silence must stay silent / monitoring, never emergency
        silence = np.zeros(TARGET_SAMPLES, dtype=np.float32)
        res_sil = self.predictor.predict_window(silence, SAMPLE_RATE, machine_type="pump")
        self.assertEqual(res_sil.category, "silence")
        self.assertFalse(res_sil.scores_calibrated)
        self.assertFalse(res_sil.multi_label_supported)

        # 2. Unsupported machine type in Mode 2 refuses to fabricate normal/abnormal condition
        rows = load_manifest_rows(MODE1_MANIFEST_PATH, valid_labels=PRIORITY_CLASS_NAMES)
        _, _, test_rows = split_rows_by_source_group(rows, seed=RANDOM_SEED, label_key="project_label")
        siren_row = next(r for r in test_rows if r["project_label"] == "siren")
        siren_audio = _load_clip_mono(siren_row["clip_relpath"])
        res_unsup = self.predictor.predict_window(siren_audio, SAMPLE_RATE, machine_type="conveyor", monitoring_mode="machine")
        self.assertFalse(res_unsup.model_ready)
        self.assertEqual(res_unsup.machine_condition, "unavailable")

        # 3. Direct DCASE test pump clips run directly through genuine Mode 2 SNN
        mach_rows = load_manifest_rows(MACHINERY_MANIFEST_PATH)
        pump_norm = next(r for r in mach_rows if r["machine_type"] == "pump" and r["split"] == "test" and r["condition"] == "normal")
        pump_abn = next(r for r in mach_rows if r["machine_type"] == "pump" and r["split"] == "test" and r["condition"] == "abnormal")

        net, m_meta, _ = self.predictor.machinery_models["pump"]
        self.assertIsInstance(net, SpikingConvClassifier)
        self.assertTrue(m_meta.get("is_genuine_snn"))
        self.assertGreater(float(m_meta["threshold"]), 0.0)

        norm_audio = _load_clip_mono(pump_norm["clip_relpath"])
        abn_audio = _load_clip_mono(pump_abn["clip_relpath"])
        for clip in (norm_audio, abn_audio):
            res_m = self.predictor.predict_window(clip, SAMPLE_RATE, machine_type="pump", monitoring_mode="machine")
            self.assertTrue(res_m.model_ready)
            self.assertEqual(res_m.category, "machinery")
            self.assertIn(res_m.machine_condition, {"normal", "abnormal"})
            self.assertIsNotNone(res_m.spike_rate_hz)

    def test_live_backend_websocket_streams_real_model_detections(self):
        rows = load_manifest_rows(MODE1_MANIFEST_PATH, valid_labels=PRIORITY_CLASS_NAMES)
        _, _, test_rows = split_rows_by_source_group(rows, seed=RANDOM_SEED, label_key="project_label")
        siren_row = next(r for r in test_rows if r["project_label"] == "siren")
        audio = _load_clip_mono(siren_row["clip_relpath"])

        # Loop the 2s test siren clip through FileAudioTransport -> AcousticMonitorService -> WebSocket
        loop_audio = np.tile(audio, 4)
        transport = FileAudioTransport(loop_audio, sample_rate=SAMPLE_RATE, chunk_samples=1600, realtime=False)
        cfg = BackendConfig(confirm_windows=2, clear_windows=3, monitoring_mode="alarm_siren", machine_type="pump")
        svc = AcousticMonitorService(cfg, predictor=self.predictor, transport=transport)
        app = create_app(svc)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        t_srv = threading.Thread(target=server.run, daemon=True)
        t_srv.start()
        try:
            deadline = time.time() + 15.0
            while not server.started and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(server.started, "Test uvicorn server did not start in time")

            health = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=5).json()
            self.assertTrue(health["model_ready"])
            self.assertIn("pump", health["supported_machine_types"])
            self.assertIn("fan", health["supported_machine_types"])

            time.sleep(0.30)
            det_msg, log_line = svc.run_single_inference()
            self.assertTrue(det_msg["model_ready"])
            self.assertTrue(det_msg["hardware_connected"])
            self.assertIsNone(det_msg["azimuth"])  # Mono laptop pathway never invents azimuth
            self.assertEqual(det_msg["scores_calibrated"], self.predictor.scores_calibrated)
            self.assertIn(det_msg["category"], {"alarm", "siren", "machinery", "unknown", "silence"})
            self.assertNotEqual(det_msg["category"], "impact")

            with ws_connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5) as ws:
                status_frame = json.loads(ws.recv(timeout=5))
                self.assertEqual(status_frame["type"], "status")
                self.assertIn(status_frame["model"], {"HYBRID YAMNET+SNN (3 CLS)", "PRIORITY SNN (3 CLS)"})
                self.assertEqual(status_frame["monitoring_mode"], "alarm_siren")

                # Switch audio source dynamically to BrowserMicTransport via WebSocket and stream 48 kHz PCM
                ws.send(json.dumps({
                    "type": "audio_source_start",
                    "source": "browser_mic",
                    "device": "Test Laptop Mic",
                    "sample_rate": 48000,
                    "channels": 1,
                }))
                # Resample test 16k clip up to 48k (3x) and send binary float32 PCM chunks
                pcm48 = np.repeat(audio, 3).astype("<f4")
                for start in range(0, len(pcm48), 4096):
                    ws.send(pcm48[start : start + 4096].tobytes())
                time.sleep(0.20)
                det_browser, _ = svc.run_single_inference()
                self.assertTrue(det_browser["model_ready"])
                self.assertTrue(det_browser["hardware_connected"])
                self.assertIsNone(det_browser["azimuth"])
                self.assertIn(det_browser["category"], {"alarm", "siren", "machinery", "unknown", "silence"})
                self.assertEqual(svc.build_status_message()["audio_source"], "browser_mic")

                # Report mic error -> must surface Monitoring unavailable without pretending sound stopped
                ws.send(json.dumps({"type": "audio_source_error", "reason": "MICROPHONE PERMISSION DENIED"}))
                time.sleep(0.10)
                self.assertFalse(svc._connected)
                self.assertEqual(svc._last_error, "MICROPHONE PERMISSION DENIED")

                # Explicit stop or switch restores clean state without exception
                ws.send(json.dumps({"type": "audio_source_stop"}))
                time.sleep(0.10)
        finally:
            server.should_exit = True
            t_srv.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()

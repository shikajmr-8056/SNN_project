"""Tests for backend alert lifecycle, machinery fault logic, disconnect handling, and Starlette API/WS."""

import pathlib
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np
import requests
import uvicorn
from websockets.sync.client import connect as ws_connect

from acoustic_snn.inference.predictor import EventPredictor, PredictionResult
from acoustic_snn.utils.config import SAMPLE_RATE
from backend.app.alerts.lifecycle import EventLifecycleManager
from backend.app.config import BackendConfig
from backend.app.devices.transports.browser_mic import BrowserMicTransport
from backend.app.devices.transports.file_stream import FileAudioTransport
from backend.app.devices.transports.laptop_mic import LaptopMicTransport
from backend.app.devices.transports.pico_usb import PICO_STATUS_TEXT, SerialPortInfo
from backend.app.main import create_app
from backend.app.services.monitor import AcousticMonitorService


def _pred(category: str | None, *, model_ready: bool = True, score: float | None = 0.85,
          machine_type: str | None = None, machine_condition: str | None = None) -> PredictionResult:
    return PredictionResult(
        model_ready=model_ready,
        category=category,
        score=score,
        scores_calibrated=False,
        rms_db=-20.0 if category != "silence" else -80.0,
        spike_rate_hz=12.0 if model_ready else None,
        machine_type=machine_type,
        machine_condition=machine_condition,
        anomaly_score=0.5 if machine_condition == "normal" else (5.0 if machine_condition == "abnormal" else None),
        anomaly_threshold=2.0 if machine_condition in ("normal", "abnormal") else None,
        reason="test",
    )


class TestLifecycleAndMachineryRules(unittest.TestCase):
    def test_alarm_activation_persistence_and_resolution(self):
        lm = EventLifecycleManager(confirm_windows=2, clear_windows=3)
        # First window: pending confirmation
        out1, log1 = lm.step(_pred("alarm"))
        self.assertFalse(out1.alert_active)
        self.assertIsNone(log1)

        # Second consecutive window: alert activates
        out2, log2 = lm.step(_pred("alarm"))
        self.assertTrue(out2.alert_active)
        self.assertEqual(out2.alert_severity, "high")
        self.assertEqual(out2.display_label, "Alarm detected")
        self.assertIn("ALERT ACTIVE", log2 or "")

        # Silence for 2 windows: stays active (hysteresis prevents flicker)
        out3, _ = lm.step(_pred("silence", score=None))
        out4, _ = lm.step(_pred("silence", score=None))
        self.assertTrue(out3.alert_active)
        self.assertTrue(out4.alert_active)

        # 3rd silence window: clears alert cleanly
        out5, log5 = lm.step(_pred("silence", score=None))
        self.assertFalse(out5.alert_active)
        self.assertEqual(out5.alert_state, "resolved")
        self.assertIn("ALERT RESOLVED", log5 or "")

    def test_normal_and_unavailable_machinery_never_raise_fault_alert(self):
        lm = EventLifecycleManager(confirm_windows=1, clear_windows=2)
        out_norm, log_norm = lm.step(_pred("machinery", machine_type="fan", machine_condition="normal"))
        self.assertFalse(out_norm.alert_active)
        self.assertEqual(out_norm.display_label, "Normal operation (fan)")
        self.assertIsNone(log_norm)

        out_unav, _ = lm.step(_pred("machinery", machine_type=None, machine_condition="unavailable"))
        self.assertFalse(out_unav.alert_active)
        self.assertEqual(out_unav.display_label, "Machine condition unavailable")

    def test_abnormal_machinery_raises_warning_alert(self):
        lm = EventLifecycleManager(confirm_windows=2, clear_windows=2)
        lm.step(_pred("machinery", machine_type="pump", machine_condition="abnormal"))
        out, log_msg = lm.step(_pred("machinery", machine_type="pump", machine_condition="abnormal"))
        self.assertTrue(out.alert_active)
        self.assertEqual(out.alert_severity, "warning")
        self.assertEqual(out.display_label, "Possible abnormal machine sound")
        self.assertIn("ALERT ACTIVE", log_msg or "")

    def test_disconnect_does_not_claim_sound_stopped(self):
        lm = EventLifecycleManager(confirm_windows=1, clear_windows=2)
        lm.step(_pred("siren"))
        disc = lm.disconnect_output("Mic unplugged")
        self.assertFalse(disc.hardware_connected)
        self.assertEqual(disc.display_label, "Monitoring unavailable")
        self.assertEqual(disc.alert_state, "unavailable")
        msg = disc.to_detection_message()
        self.assertFalse(msg["hardware_connected"])
        self.assertIsNone(msg["azimuth"])
        self.assertEqual(msg["secondary_events"], [])

    def test_confirmation_avoids_duplicate_alerts_and_ignores_unknown_sounds(self):
        lm = EventLifecycleManager(confirm_windows=2, clear_windows=3)
        # Unknown/uncertain single or repeated sounds must never raise an alarm/siren alert
        u1, lu1 = lm.step(_pred("unknown", score=0.31))
        self.assertFalse(u1.alert_active)
        self.assertEqual(u1.display_label, "Unknown / uncertain")
        self.assertIsNone(lu1)

        # Background monitoring does not raise alerts
        b1, lb1 = lm.step(_pred("background", score=0.60))
        self.assertFalse(b1.alert_active)
        self.assertEqual(b1.display_label, "Monitoring — no target event")
        self.assertIsNone(lb1)

        # Single alarm glitch followed by background does NOT activate alert
        o1, _ = lm.step(_pred("alarm"))
        self.assertFalse(o1.alert_active)
        self.assertEqual(o1.alert_state, "monitoring")
        lm.step(_pred("background"))

        # Two consecutive alarm windows activate once; continuing windows avoid duplicates
        lm.step(_pred("alarm"))
        o3, l3 = lm.step(_pred("alarm"))
        self.assertTrue(o3.alert_active)
        self.assertEqual(o3.display_label, "Alarm detected")
        self.assertIn("Alarm detected", l3 or "")

        o4, l4 = lm.step(_pred("alarm"))
        o5, l5 = lm.step(_pred("alarm"))
        self.assertEqual(o4.alert_id, o3.alert_id)
        self.assertEqual(o5.alert_id, o3.alert_id)
        self.assertIsNone(l4)
        self.assertIsNone(l5)


class TestBackendTransportAndApi(unittest.TestCase):
    def test_missing_laptop_mic_raises_clear_error(self):
        transport = LaptopMicTransport()
        with patch("backend.app.devices.transports.laptop_mic.list_input_devices", return_value=[]):
            with self.assertRaises(RuntimeError) as ctx:
                transport.start(lambda _c: None, lambda _e: None)
        self.assertIn("MICROPHONE NOT FOUND", str(ctx.exception))

    def test_backend_with_file_audio_transport_and_websocket(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_be_test_"))
        try:
            # Predictor with no trained checkpoint -> must report model_ready=False while telemetry works
            pred = EventPredictor(tmp / "no_evt", tmp / "no_mach")
            t = np.linspace(0, 2.0, SAMPLE_RATE * 2, endpoint=False)
            sig = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            file_tr = FileAudioTransport(sig, sample_rate=SAMPLE_RATE, chunk_samples=1600, realtime=False)
            svc = AcousticMonitorService(BackendConfig(), predictor=pred, transport=file_tr)
            app = create_app(svc)

            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()

            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
            t_srv = threading.Thread(target=server.run, daemon=True)
            t_srv.start()
            try:
                deadline = time.time() + 8.0
                while not server.started and time.time() < deadline:
                    time.sleep(0.05)

                r = requests.get(f"http://127.0.0.1:{port}/api/health", timeout=5)
                self.assertEqual(r.status_code, 200)
                self.assertFalse(r.json()["model_ready"])

                # Configurable activation/clearing/hop thresholds via REST
                upd = requests.post(
                    f"http://127.0.0.1:{port}/api/config",
                    json={"confirm_windows": 3, "clear_windows": 5, "hop_sec": 0.25},
                    timeout=5,
                )
                self.assertEqual(upd.status_code, 200)
                cfg_now = requests.get(f"http://127.0.0.1:{port}/api/config", timeout=5).json()
                self.assertEqual(cfg_now["confirm_windows"], 3)
                self.assertEqual(cfg_now["clear_windows"], 5)
                self.assertEqual(cfg_now["hop_sec"], 0.25)
                self.assertTrue(cfg_now["supported_audio_sources"]["pico_usb_cdc"]["available"])

                # Wait briefly for FileAudioTransport chunks to buffer >= 1s
                time.sleep(0.25)
                telem = svc._compute_telemetry()
                self.assertIsNotNone(telem)
                self.assertEqual(len(telem["spectrum"]), 64)
                det_msg, _ = svc.run_single_inference()
                self.assertFalse(det_msg["model_ready"])
                self.assertEqual(det_msg["display_label"], "Model not ready")
                self.assertIsNone(det_msg["azimuth"])

                import json
                with ws_connect(f"ws://127.0.0.1:{port}/ws", open_timeout=5) as ws:
                    first = json.loads(ws.recv(timeout=5))
                    self.assertEqual(first["type"], "status")
                    self.assertEqual(first["model"], "MODEL NOT READY")

                pico_no_port = requests.post(
                    f"http://127.0.0.1:{port}/api/serial/connect",
                    json={"port": "", "baudrate": 115200},
                    timeout=5,
                )
                self.assertEqual(pico_no_port.status_code, 400)
                self.assertIn("NO SERIAL PORT SELECTED", pico_no_port.json()["error"])

                pico_missing = requests.post(
                    f"http://127.0.0.1:{port}/api/serial/connect",
                    json={"port": "COM99", "baudrate": 115200},
                    timeout=5,
                )
                self.assertEqual(pico_missing.status_code, 404)
                self.assertIn("NOT FOUND", pico_missing.json()["error"])

                with patch(
                    "backend.app.devices.transports.pico_usb.list_serial_ports",
                    return_value=[SerialPortInfo(port="COM7", description="USB Serial Device (COM7)")],
                ):
                    ports_resp = requests.get(f"http://127.0.0.1:{port}/api/serial/ports", timeout=5).json()
                    self.assertEqual(ports_resp["ports"][0]["port"], "COM7")
                    self.assertEqual(ports_resp["status_text"], PICO_STATUS_TEXT)

                    pico_connect = requests.post(
                        f"http://127.0.0.1:{port}/api/serial/connect",
                        json={"port": "COM7", "baudrate": 921600},
                        timeout=5,
                    )
                    # Unattached virtual port COM7 returns serial open failure (502) rather than 501 stub
                    self.assertIn(pico_connect.status_code, (409, 502))
                    self.assertFalse(pico_connect.json()["connected"])

                    pico_disc = requests.post(f"http://127.0.0.1:{port}/api/serial/disconnect", timeout=5)
                    self.assertEqual(pico_disc.status_code, 200)
                    self.assertTrue(pico_disc.json()["disconnected"])
            finally:
                server.should_exit = True
                t_srv.join(timeout=3.0)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_browser_mic_resamples_and_handles_invalid_samples(self):
        captured = []
        tr = BrowserMicTransport(device_name="USB Mic", orig_sample_rate=48000, target_sample_rate=16000)
        tr.start(lambda c: captured.append(c), lambda _e: None)
        t = np.linspace(0.0, 0.25, 12000, endpoint=False, dtype=np.float32)  # 0.25s @ 48 kHz
        pcm = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        pcm[0] = np.nan
        tr.push_pcm(pcm)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].shape, (4000, 1))  # 0.25s @ 16 kHz
        self.assertTrue(np.all(np.isfinite(captured[0])))

    def test_pico_port_in_use_error_reported_accurately(self):
        import builtins
        import types
        from backend.app.devices.transports.pico_usb import PicoSerialError, PicoUsbCdcTransport

        fake_serial_mod = types.SimpleNamespace(
            Serial=lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("Access is denied"))
        )
        orig_import = builtins.__import__

        def _mock_import(name, *args, **kwargs):
            if name == "serial":
                return fake_serial_mod
            return orig_import(name, *args, **kwargs)

        tr = PicoUsbCdcTransport(port="COM7", baudrate=115200)
        with patch("backend.app.devices.transports.pico_usb.list_serial_ports", return_value=[SerialPortInfo(port="COM7")]), \
             patch("builtins.__import__", side_effect=_mock_import):
            with self.assertRaises(PicoSerialError) as ctx:
                tr.start(lambda _c: None, lambda _e: None)
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertIn("IN USE", str(ctx.exception))

    def test_monitoring_mode_switching_and_unsupported_machine(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_mode_test_"))
        try:
            pred = EventPredictor(tmp / "no_evt", tmp / "no_mach")
            t = np.linspace(0, 2.0, SAMPLE_RATE * 2, endpoint=False)
            sig = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            file_tr = FileAudioTransport(sig, sample_rate=SAMPLE_RATE, chunk_samples=1600, realtime=False)
            svc = AcousticMonitorService(BackendConfig(monitoring_mode="machine", machine_type="conveyor"), predictor=pred, transport=file_tr)
            svc._connected = True
            svc._ring.extend(sig.tolist())
            status = svc.build_status_message()
            self.assertEqual(status["monitoring_mode"], "machine")
            self.assertFalse(status["model_ready"])
            self.assertIn("UNAVAILABLE", status["model"])
            det, _ = svc.run_single_inference()
            self.assertFalse(det["model_ready"])
            self.assertEqual(det["machine_condition"], "unavailable")
            self.assertEqual(det["display_label"], "Unsupported / unknown machine")
            svc.set_monitoring_mode("alarm_siren")
            self.assertEqual(svc.config.monitoring_mode, "alarm_siren")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

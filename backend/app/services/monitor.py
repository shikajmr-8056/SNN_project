"""Live acoustic monitoring service: ring buffer, telemetry, SNN inference, and WebSocket broadcast."""

import asyncio
from collections import deque
import json
import threading
import time
import numpy as np

from acoustic_snn.inference.predictor import EventPredictor
from acoustic_snn.preprocessing.pipeline_transform import compute_rms_dbfs
from backend.app.alerts.lifecycle import EventLifecycleManager
from backend.app.config import BackendConfig
from backend.app.devices.transports.base import AudioTransport
from backend.app.devices.transports.browser_mic import BrowserMicTransport
from backend.app.devices.transports.laptop_mic import LaptopMicTransport
from backend.app.devices.transports.pico_usb import PICO_STATUS_TEXT, PicoSerialError


class AcousticMonitorService:
    """Orchestrates live audio capture, telemetry frames, SNN inference, and WebSocket subscribers."""

    def __init__(
        self,
        config: BackendConfig | None = None,
        predictor: EventPredictor | None = None,
        transport: AudioTransport | None = None,
    ):
        self.config = config or BackendConfig()
        self.predictor = predictor or EventPredictor(
            silence_db_threshold=self.config.silence_db_threshold,
            unknown_confidence_threshold=self.config.unknown_confidence_threshold,
            unknown_margin_threshold=self.config.unknown_margin_threshold,
        )
        self.lifecycle = EventLifecycleManager(
            confirm_windows=self.config.confirm_windows,
            clear_windows=self.config.clear_windows,
        )
        self._transport: AudioTransport = transport or LaptopMicTransport(
            device_id=self.config.mic_device_id,
            sample_rate=self.config.sample_rate,
        )

        self._ring_capacity = int(self.config.sample_rate * self.config.window_sec)
        self._ring: deque[float] = deque(maxlen=self._ring_capacity)
        self._ring_lock = threading.Lock()
        self._latest_chunk: np.ndarray = np.zeros(1024, dtype=np.float32)

        self._clients: set = set()
        self._browser_audio_owner = None
        self._host_transport: AudioTransport | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        self._connected = False
        self._last_error: str | None = None
        self._latest_detection: dict | None = None
        self._latest_status: dict | None = None
        self._last_inference_ms: float | None = None
        self._infer_task: asyncio.Task | None = None
        self._telem_task: asyncio.Task | None = None

    def _on_audio(self, chunk: np.ndarray) -> None:
        mono = np.asarray(chunk[:, 0], dtype=np.float32)
        with self._ring_lock:
            self._ring.extend(mono.tolist())
            self._latest_chunk = mono

    def _schedule_broadcast(self, payload: dict) -> None:
        if not (self._loop and self._loop.is_running()):
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            self._loop.create_task(self._broadcast(payload))
        else:
            asyncio.run_coroutine_threadsafe(self._broadcast(payload), self._loop)

    def _on_transport_error(self, msg: str) -> None:
        self._connected = False
        self._last_error = msg
        out = self.lifecycle.disconnect_output(msg)
        self._schedule_broadcast(out.to_detection_message())
        self._schedule_broadcast({"type": "log", "text": f"MONITORING UNAVAILABLE: {msg}"})

    def start_capture(self) -> tuple[bool, str]:
        try:
            self._transport.start(self._on_audio, self._on_transport_error)
            self._connected = True
            self._last_error = None
            return True, "Capture started"
        except PicoSerialError:
            self._connected = False
            raise
        except Exception as exc:
            self._connected = False
            self._last_error = str(exc)
            return False, str(exc)

    def stop_capture(self) -> None:
        self._connected = False
        self._transport.stop()

    def switch_transport(self, new_transport: AudioTransport) -> tuple[bool, str]:
        self.stop_capture()
        with self._ring_lock:
            self._ring.clear()
        self.lifecycle.reset()
        if not isinstance(new_transport, BrowserMicTransport):
            self._browser_audio_owner = None
            self._host_transport = None
        self._transport = new_transport
        try:
            ok, msg = self.start_capture()
        except PicoSerialError as exc:
            self._connected = False
            self._last_error = str(exc)
            self._schedule_broadcast(self.build_status_message())
            self._schedule_broadcast(self.lifecycle.disconnect_output(str(exc)).to_detection_message())
            raise
        self._schedule_broadcast(self.build_status_message())
        if not ok:
            self._schedule_broadcast(self.lifecycle.disconnect_output(msg).to_detection_message())
        return ok, msg

    def activate_backend_mic(self, device_id: int | None = None) -> tuple[bool, str]:
        if device_id is not None:
            self.config.mic_device_id = device_id
        return self.switch_transport(
            LaptopMicTransport(device_id=self.config.mic_device_id, sample_rate=self.config.sample_rate)
        )

    def set_machine_type(self, machine_type: str) -> None:
        self.config.machine_type = machine_type
        self.lifecycle.reset()

    def set_monitoring_mode(self, mode: str, machine_type: str | None = None) -> None:
        normalized = "machine" if str(mode).strip().lower() == "machine" else "alarm_siren"
        self.config.monitoring_mode = normalized
        if machine_type is not None:
            self.config.machine_type = machine_type
        self.lifecycle.reset()
        self._schedule_broadcast(self.build_status_message())

    def build_status_message(self) -> dict:
        t_info = self._transport.status_payload()
        mode = self.config.monitoring_mode
        if mode == "machine":
            mtype = self.config.machine_type
            supported = self.predictor.supported_machine_types
            if mtype and mtype in supported:
                pstatus = self.predictor.machinery_statuses.get(mtype, "validated")
                model_obj = self.predictor.machinery_models[mtype][0]
                is_snn = hasattr(model_obj, "lif1")
                arch_tag = "SNN" if is_snn else "AE (CONVENTIONAL)"
                model_label = f"{mtype.upper()} {arch_tag}" + (" (EXPERIMENTAL)" if pstatus == "experimental" else "")
                mode_ready = True
            else:
                model_label = "UNSUPPORTED / UNAVAILABLE MACHINE"
                mode_ready = False
        else:
            mode_ready = self.predictor.is_ready
            if mode_ready:
                is_priority = getattr(self.predictor.event_meta, "get", lambda *_: None)("mode") == "alarm_siren"
                prefix = "PRIORITY SNN" if is_priority else "EVENT SNN"
                model_label = f"{prefix} ({len(self.predictor.event_class_names)} CLS)"
            else:
                model_label = "MODEL NOT READY"
        return {
            "type": "status",
            "audio_source": getattr(self._transport, "source_kind", "unknown"),
            "device": t_info.get("device") if self._connected else f"DISCONNECTED ({self._last_error or 'NO AUDIO'})",
            "channels": t_info.get("channels"),
            "sample_rate": t_info.get("sample_rate"),
            "model": model_label,
            "latency_ms": round(self.config.hop_sec * 1000.0, 1),
            "inference_ms": self._last_inference_ms,
            "firmware": t_info.get("firmware"),
            "hardware_connected": self._connected,
            "model_ready": mode_ready,
            "monitoring_mode": mode,
            "supported_machine_types": self.predictor.supported_machine_types,
            "machine_profiles": self.predictor.machinery_statuses,
            "machine_type": self.config.machine_type,
        }

    def _compute_telemetry(self) -> dict | None:
        with self._ring_lock:
            if len(self._ring) < 256:
                return None
            # Latest 1024 samples for responsive spectrum & waveform
            buf = np.array(list(self._ring)[-1024:], dtype=np.float32)

        db = compute_rms_dbfs(buf)
        level = float(np.clip((db + 60.0) / 60.0, 0.0, 1.0))

        # 64-bin normalized magnitude spectrum
        win = np.hanning(len(buf))
        fft_mag = np.abs(np.fft.rfft(buf * win))
        freqs = np.fft.rfftfreq(len(buf), d=1.0 / self.config.sample_rate)
        # Compress log magnitude into [0, 1]
        db_spec = 20.0 * np.log10(np.maximum(fft_mag / max(len(buf) / 2.0, 1.0), 1e-5))
        norm_spec = np.clip((db_spec + 80.0) / 70.0, 0.0, 1.0)
        bins = 64
        edges = np.array_split(norm_spec, bins)
        spectrum = [float(np.mean(b)) if len(b) else 0.0 for b in edges]

        audible = db > self.config.silence_db_threshold
        peak_hz = None
        centroid_hz = None
        if audible and fft_mag.size > 1:
            idx = int(np.argmax(fft_mag[1:]) + 1)
            peak_hz = float(freqs[idx])
            mag_sum = float(np.sum(fft_mag[1:]))
            if mag_sum > 0:
                centroid_hz = float(np.sum(freqs[1:] * fft_mag[1:]) / mag_sum)

        step = max(1, len(buf) // 256)
        waveform = np.clip(buf[::step][:256], -1.0, 1.0).tolist()
        return {
            "type": "telemetry",
            "level": level,
            "db": round(db, 2),
            "spectrum": spectrum,
            "waveform": waveform,
            "mics": [level],
            "peak_hz": round(peak_hz, 1) if peak_hz is not None else None,
            "centroid_hz": round(centroid_hz, 1) if centroid_hz is not None else None,
            "snr_db": None,
        }

    def run_single_inference(self) -> tuple[dict, str | None]:
        """Run one SNN + lifecycle step on the current ring buffer (also used in tests)."""
        if not self._connected:
            out = self.lifecycle.disconnect_output(self._last_error or "Microphone disconnected")
            return out.to_detection_message(), None

        with self._ring_lock:
            buf = np.array(self._ring, dtype=np.float32)

        mtype = None if self.config.machine_type in ("", "none", None) else self.config.machine_type
        t0 = time.perf_counter()
        pred = self.predictor.predict_window(
            buf,
            self.config.sample_rate,
            machine_type=mtype,
            monitoring_mode=self.config.monitoring_mode,
        )
        self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        azimuth = None  # Single laptop microphone cannot measure direction
        out, log_msg = self.lifecycle.step(pred, azimuth=azimuth)
        msg = out.to_detection_message()
        self._latest_detection = msg
        return msg, log_msg

    async def _broadcast(self, payload: dict) -> None:
        if not self._clients:
            return
        text = json.dumps(payload)
        dead = []
        for ws in list(self._clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    async def _telemetry_loop(self) -> None:
        interval = 1.0 / max(self.config.telemetry_hz, 1.0)
        while self._running:
            if self._connected:
                msg = self._compute_telemetry()
                if msg is not None:
                    await self._broadcast(msg)
            await asyncio.sleep(interval)

    async def _inference_loop(self) -> None:
        # Warm up Librosa/Numba MFCC + PyTorch once off the event loop as capture starts
        if self.predictor.is_ready:
            dummy = np.full(int(self.config.sample_rate * self.config.window_sec), 0.05, dtype=np.float32)
            await asyncio.to_thread(self.predictor.predict_window, dummy, self.config.sample_rate)
        while self._running:
            with self._ring_lock:
                ready = len(self._ring) >= self.config.sample_rate  # Wait for >= 1 s audio before first pass
            if not self._connected:
                msg = self.lifecycle.disconnect_output(self._last_error or "Microphone disconnected").to_detection_message()
                await self._broadcast(msg)
            elif ready:
                msg, log_msg = await asyncio.to_thread(self.run_single_inference)
                await self._broadcast(msg)
                if log_msg:
                    await self._broadcast({"type": "log", "text": log_msg})
            await asyncio.sleep(self.config.hop_sec)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._running = True
        ok, msg = self.start_capture()
        if not ok:
            self._last_error = msg
        self._telem_task = asyncio.create_task(self._telemetry_loop())
        self._infer_task = asyncio.create_task(self._inference_loop())

    async def stop(self) -> None:
        self._running = False
        for t in (self._telem_task, self._infer_task):
            if t is not None:
                t.cancel()
        self.stop_capture()

    async def register_ws(self, ws) -> None:
        await ws.accept()
        self._clients.add(ws)
        await ws.send_text(json.dumps(self.build_status_message()))
        if not self.predictor.is_ready:
            await ws.send_text(json.dumps({"type": "log", "text": f"MODEL NOT READY: {self.predictor.model_error}"}))
        if not self._connected:
            await ws.send_text(json.dumps({"type": "log", "text": f"AUDIO SOURCE ERROR: {self._last_error}"}))
            await ws.send_text(json.dumps(self.lifecycle.disconnect_output(self._last_error or "No audio source").to_detection_message()))
        explicit_stop = False
        try:
            while True:
                msg = await ws.receive()
                mtype = msg.get("type")
                if mtype == "websocket.disconnect":
                    break
                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    if isinstance(self._transport, BrowserMicTransport) and self._browser_audio_owner is ws:
                        samples = np.frombuffer(raw_bytes, dtype="<f4")
                        self._transport.push_pcm(samples)
                    continue
                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    cmd = json.loads(raw_text)
                except Exception:
                    continue
                cmd_type = cmd.get("type")
                if cmd_type == "audio_source_start":
                    if "monitoring_mode" in cmd:
                        self.set_monitoring_mode(str(cmd["monitoring_mode"]), cmd.get("machine_type"))
                    src = str(cmd.get("source") or "browser_mic")
                    if src == "browser_mic":
                        if not isinstance(self._transport, BrowserMicTransport):
                            self._host_transport = self._transport
                        dev_name = str(cmd.get("device") or "Browser Microphone")
                        sr = int(cmd.get("sample_rate") or 48000)
                        ch = int(cmd.get("channels") or 1)
                        self._browser_audio_owner = ws
                        self.switch_transport(
                            BrowserMicTransport(
                                device_name=dev_name,
                                orig_sample_rate=sr,
                                target_sample_rate=self.config.sample_rate,
                                input_channels=ch,
                            )
                        )
                        await self._broadcast({"type": "log", "text": f"LAPTOP / USB MIC STREAMING TO SNN ({dev_name} @ {sr} HZ -> 16000 HZ)."})
                    elif src == "backend_mic":
                        dev_id = cmd.get("mic_device_id")
                        parsed_id = None if dev_id in ("", None) else int(dev_id)
                        self.activate_backend_mic(parsed_id)
                        await self._broadcast({"type": "log", "text": "BACKEND HOST MICROPHONE STREAMING TO SNN."})
                    elif src == "pico_usb_cdc":
                        await self._broadcast({"type": "log", "text": PICO_STATUS_TEXT})
                elif cmd_type == "audio_source_error":
                    reason = str(cmd.get("reason") or "MICROPHONE ERROR")
                    if self._browser_audio_owner is ws or not self._connected:
                        self.stop_capture()
                        self._last_error = reason
                        await self._broadcast(self.build_status_message())
                        await self._broadcast(self.lifecycle.disconnect_output(reason).to_detection_message())
                        await self._broadcast({"type": "log", "text": f"MONITORING UNAVAILABLE: {reason}"})
                elif cmd_type == "audio_source_stop":
                    explicit_stop = True
                    if self._browser_audio_owner is ws:
                        self._browser_audio_owner = None
                        if self._host_transport is not None:
                            self.switch_transport(self._host_transport)
                        else:
                            self.activate_backend_mic()
        except Exception:
            pass
        finally:
            self._clients.discard(ws)
            if self._browser_audio_owner is ws:
                self._browser_audio_owner = None
                if not explicit_stop:
                    self._on_transport_error("Browser microphone stream disconnected")
                elif self._host_transport is not None:
                    self.switch_transport(self._host_transport)
                else:
                    self.activate_backend_mic()

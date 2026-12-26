"""Live acoustic monitoring service: ring buffer, telemetry, SNN inference, and WebSocket broadcast."""

import asyncio
from collections import deque
from dataclasses import replace
import json
import math
import threading
import time
import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi
import torch

from acoustic_snn.inference.machinery_baseline import fit_mode2_v3_baseline, fit_normal_baseline
from acoustic_snn.inference.predictor import EventPredictor, PredictionResult
from acoustic_snn.localization.array_360 import ArrayLocalizer360
from acoustic_snn.networks.hybrid_classifier import HybridSnnYamnetClassifier
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier, SpikingMachineSNN
from acoustic_snn.preprocessing.pipeline_transform import compute_rms_dbfs, prepare_audio_window
from acoustic_snn.utils.config import TARGET_SAMPLES
from backend.app.alerts.lifecycle import EventLifecycleManager
from backend.app.config import BackendConfig
from backend.app.devices.transports.base import AudioTransport
from backend.app.devices.transports.browser_mic import BrowserMicTransport
from backend.app.devices.transports.laptop_mic import LaptopMicTransport
from backend.app.devices.transports.pico_usb import PICO_STATUS_TEXT, PicoSerialError, PicoUsbCdcTransport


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
        self._mc_chunks: deque[np.ndarray] = deque()
        self._mc_samples: int = 0
        self._mc_sample_rate: int = int(getattr(self._transport, "sample_rate", self.config.sample_rate) or self.config.sample_rate)
        self._ring_lock = threading.Lock()
        self._latest_chunk: np.ndarray = np.zeros(1024, dtype=np.float32)
        self._localizer = ArrayLocalizer360()
        self._ema_scores: dict[str, float] = {}
        self._ema_alpha: float = 0.55
        self._m2_ema_score: float | None = None
        self._m2_ema_alpha: float = 0.45
        self._circ_sin: float | None = None
        self._circ_cos: float | None = None
        self._telem_sos_sr: int | None = None
        self._telem_sos: np.ndarray | None = None
        self._mc_telem_sos_sr: int | None = None
        self._mc_telem_sos: np.ndarray | None = None
        self._dc_hp_sos_sr: int | None = None
        self._dc_hp_sos: np.ndarray | None = None
        self._dc_hp_zi: np.ndarray | None = None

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

    def _highpass_telemetry(self, arr: np.ndarray, sample_rate: int, multichannel: bool = False) -> np.ndarray:
        """Strip DC offset and subsonic (<80 Hz) rumble before RMS, waveform, and peak_hz."""
        if arr.shape[0] < 32:
            return arr - np.mean(arr, axis=0, keepdims=True)
        ac = arr - np.mean(arr, axis=0, keepdims=True)
        cutoff = min(80.0, 0.25 * float(sample_rate))
        if multichannel:
            if self._mc_telem_sos_sr != sample_rate or self._mc_telem_sos is None:
                self._mc_telem_sos = butter(4, cutoff, btype="high", fs=float(sample_rate), output="sos")
                self._mc_telem_sos_sr = sample_rate
            return sosfilt(self._mc_telem_sos, ac, axis=0).astype(np.float32)
        if self._telem_sos_sr != sample_rate or self._telem_sos is None:
            self._telem_sos = butter(4, cutoff, btype="high", fs=float(sample_rate), output="sos")
            self._telem_sos_sr = sample_rate
        return sosfilt(self._telem_sos, ac, axis=0).astype(np.float32)

    def _reset_filters_and_smoothers(self) -> None:
        self._ema_scores.clear()
        self._m2_ema_score = None
        self._circ_sin = None
        self._circ_cos = None
        self._dc_hp_zi = None

    def _on_audio(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 4:
            mc = np.ascontiguousarray(arr[:, :4], dtype=np.float32)
            src_sr = int(getattr(self._transport, "sample_rate", self.config.sample_rate) or self.config.sample_rate)
            # Remove sub-25 Hz drift on 4-ch array sum while preserving 60+ Hz siren/alarm harmonics
            mono_raw = np.mean(mc, axis=1, dtype=np.float32)
            if self._dc_hp_sos_sr != src_sr or self._dc_hp_sos is None or self._dc_hp_zi is None:
                self._dc_hp_sos = butter(2, min(25.0, 0.2 * src_sr), btype="high", fs=float(src_sr), output="sos")
                self._dc_hp_sos_sr = src_sr
                self._dc_hp_zi = sosfilt_zi(self._dc_hp_sos) * float(mono_raw[0])
            mono_clean, self._dc_hp_zi = sosfilt(self._dc_hp_sos, mono_raw, zi=self._dc_hp_zi)
            mono_clean = np.asarray(mono_clean, dtype=np.float32)
            if src_sr != self.config.sample_rate and src_sr > 0:
                g = math.gcd(self.config.sample_rate, src_sr)
                mono = resample_poly(mono_clean, self.config.sample_rate // g, src_sr // g).astype(np.float32)
            else:
                mono = mono_clean
        else:
            mc = None
            src_sr = int(self.config.sample_rate)
            mono = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float32)

        mc_cap = int(max(src_sr, self.config.sample_rate) * self.config.window_sec)
        with self._ring_lock:
            self._mc_sample_rate = src_sr
            self._ring.extend(mono.tolist())
            self._latest_chunk = mono
            if mc is not None and mc.shape[0] > 0:
                self._mc_chunks.append(mc)
                self._mc_samples += int(mc.shape[0])
                while self._mc_samples > mc_cap and self._mc_chunks:
                    excess = self._mc_samples - mc_cap
                    head = self._mc_chunks[0]
                    if head.shape[0] <= excess:
                        self._mc_chunks.popleft()
                        self._mc_samples -= int(head.shape[0])
                    else:
                        self._mc_chunks[0] = head[excess:]
                        self._mc_samples -= excess
                        break
            elif self._mc_chunks:
                self._mc_chunks.clear()
                self._mc_samples = 0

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
            self._mc_chunks.clear()
            self._mc_samples = 0
        self._reset_filters_and_smoothers()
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
        self._ema_scores.clear()
        self._m2_ema_score = None
        self.lifecycle.reset()

    def set_monitoring_mode(self, mode: str, machine_type: str | None = None) -> None:
        normalized = "machine" if str(mode).strip().lower() == "machine" else "alarm_siren"
        self.config.monitoring_mode = normalized
        if machine_type is not None:
            self.config.machine_type = machine_type
        self._ema_scores.clear()
        self._m2_ema_score = None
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
                is_hybrid = isinstance(self.predictor.event_model, HybridSnnYamnetClassifier)
                meta_mode = getattr(self.predictor.event_meta, "get", lambda *_: None)("mode")
                is_priority = meta_mode in ("alarm_siren", "priority")
                prefix = "HYBRID YAMNET+SNN" if is_hybrid else ("PRIORITY SNN" if is_priority else "EVENT SNN")
                model_label = f"{prefix} ({len(self.predictor.event_class_names)} CLS)"
            else:
                model_label = "MODEL NOT READY"
        payload = {
            "type": "status",
            "audio_source": getattr(self._transport, "source_kind", "unknown"),
            "device": t_info.get("device") if self._connected else f"DISCONNECTED ({self._last_error or 'NO AUDIO'})",
            "channels": t_info.get("channels"),
            "sample_rate": t_info.get("sample_rate"),
            "model": model_label,
            "scores_calibrated": self.predictor.scores_calibrated,
            "latency_ms": round(self.config.hop_sec * 1000.0, 1),
            "inference_ms": self._last_inference_ms,
            "firmware": t_info.get("firmware"),
            "hardware_connected": self._connected,
            "model_ready": mode_ready,
            "monitoring_mode": mode,
            "supported_machine_types": self.predictor.supported_machine_types,
            "machine_profiles": self.predictor.machinery_statuses,
            "calibrated_baselines": sorted(self.predictor.machinery_baselines.keys()),
            "machine_type": self.config.machine_type,
        }
        if isinstance(self._transport, PicoUsbCdcTransport):
            payload["usb_diagnostics"] = self._transport.diagnostics()
        return payload

    def _recent_multichannel(self, max_samples: int | None = None) -> np.ndarray | None:
        if self._mc_samples <= 0 or not self._mc_chunks:
            return None
        mc = np.concatenate(list(self._mc_chunks), axis=0)
        if max_samples is not None and mc.shape[0] > max_samples:
            mc = mc[-max_samples:]
        return mc

    def _stabilize_event_prediction(self, pred: PredictionResult) -> PredictionResult:
        """Apply temporal EMA smoothing to Mode 1 class scores or Mode 2 anomaly score."""
        if self.config.monitoring_mode == "machine":
            if (
                not pred.model_ready
                or pred.category != "machinery"
                or pred.machine_condition in ("inactive", "unknown", "calibration_required", "unavailable", None)
                or pred.anomaly_score is None
            ):
                self._m2_ema_score = None
                return pred
            a = self._m2_ema_alpha
            raw_sc = float(pred.anomaly_score)
            sm = raw_sc if self._m2_ema_score is None else (a * raw_sc + (1.0 - a) * self._m2_ema_score)
            self._m2_ema_score = sm
            thr = float(pred.anomaly_threshold if pred.anomaly_threshold is not None else 0.50)
            # Small hysteresis band prevents rapid flicker right around threshold
            if self.lifecycle._active_alert_id is not None and self.lifecycle._active_cat == "machinery:abnormal":
                cond = "abnormal" if sm >= (thr - 0.04) else "normal"
            else:
                cond = "abnormal" if sm >= thr else "normal"
            norm_p = round(max(0.0, 1.0 - sm), 4)
            abn_p = round(min(1.0, max(0.0, sm)), 4)
            return replace(
                pred,
                machine_condition=cond,
                anomaly_score=abn_p,
                score=max(norm_p, abn_p),
                class_scores={"normal": norm_p, "abnormal": abn_p},
                reason=f"Smoothed {pred.machine_type} score={abn_p:.3f} (thr={thr:.3f}) -> {cond}",
            )
        if (
            not pred.model_ready
            or pred.category in (None, "silence", "unavailable")
            or not pred.class_scores
        ):
            self._ema_scores.clear()
            return pred

        alpha = self._ema_alpha
        if not self._ema_scores or set(self._ema_scores.keys()) != set(pred.class_scores.keys()):
            smoothed = {k: float(v) for k, v in pred.class_scores.items()}
        else:
            smoothed = {
                k: alpha * float(pred.class_scores[k]) + (1.0 - alpha) * float(self._ema_scores[k])
                for k in pred.class_scores
            }
        total = sum(smoothed.values())
        if total > 0:
            smoothed = {k: round(v / total, 4) for k, v in smoothed.items()}
        self._ema_scores = smoothed

        ranked = sorted(smoothed.items(), key=lambda kv: kv[1], reverse=True)
        top1_label, top1_score = ranked[0]
        top2_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top1_score - top2_score
        if (
            top1_score < self.predictor.unknown_confidence_threshold
            or margin < self.predictor.unknown_margin_threshold
        ):
            return replace(
                pred,
                category="unknown",
                score=float(top1_score),
                class_scores=smoothed,
                reason=f"Smoothed uncertain (top={top1_label}:{top1_score:.2f}, margin={margin:.2f})",
            )
        return replace(
            pred,
            category=top1_label,
            score=float(top1_score),
            class_scores=smoothed,
            reason=f"Smoothed classification: {top1_label}",
        )

    def _smooth_direction(self, azimuth_deg: float | None, confidence: float, uncertainty_deg: float | None) -> float | None:
        """Apply circular EMA smoothing strictly across reliable consecutive directional frames."""
        if azimuth_deg is None or confidence < 0.30 or (uncertainty_deg is not None and uncertainty_deg > 50.0):
            # Never emit a stale angle when current localization is unavailable or ambiguous
            self._circ_sin = None
            self._circ_cos = None
            return None
        rad = math.radians(azimuth_deg)
        s_new, c_new = math.sin(rad), math.cos(rad)
        if self._circ_sin is None or self._circ_cos is None:
            self._circ_sin, self._circ_cos = s_new, c_new
            return round(azimuth_deg % 360.0, 1)
        prev_deg = math.degrees(math.atan2(self._circ_sin, self._circ_cos)) % 360.0
        jump = abs((azimuth_deg - prev_deg + 180.0) % 360.0 - 180.0)
        if jump > 65.0:
            self._circ_sin, self._circ_cos = s_new, c_new
        else:
            beta = 0.45
            self._circ_sin = beta * s_new + (1.0 - beta) * self._circ_sin
            self._circ_cos = beta * c_new + (1.0 - beta) * self._circ_cos
        smoothed = math.degrees(math.atan2(self._circ_sin, self._circ_cos)) % 360.0
        return round(smoothed, 1)

    def _compute_telemetry(self) -> dict | None:
        with self._ring_lock:
            if len(self._ring) < 256:
                return None
            # Pull up to 4096 samples for clean 80 Hz HPF settling, then inspect the latest 1024
            raw_mono = np.array(list(self._ring)[-4096:], dtype=np.float32)
            mc_sr = self._mc_sample_rate
            mc_tail_raw = self._recent_multichannel(max(2048, int(0.2 * mc_sr))) if getattr(self._transport, "channels", 1) == 4 else None

        buf_hp = self._highpass_telemetry(raw_mono, self.config.sample_rate, multichannel=False)
        buf = buf_hp[-1024:]

        db = compute_rms_dbfs(buf)
        level = float(np.clip((db + 60.0) / 60.0, 0.0, 1.0))
        if mc_tail_raw is not None and mc_tail_raw.shape[0] >= 256 and mc_tail_raw.shape[1] == 4:
            mc_hp = self._highpass_telemetry(mc_tail_raw, mc_sr, multichannel=True)
            mc_win = mc_hp[-min(len(mc_hp), max(1024, int(0.064 * mc_sr))):]
            mics = [
                float(np.clip((compute_rms_dbfs(mc_win[:, ch]) + 60.0) / 60.0, 0.0, 1.0))
                for ch in range(4)
            ]
        else:
            mics = [level]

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
            "mics": mics,
            "peak_hz": round(peak_hz, 1) if peak_hz is not None else None,
            "centroid_hz": round(centroid_hz, 1) if centroid_hz is not None else None,
            "snr_db": None,
        }

    def calibrate_machinery_baseline(self, machine_type: str, seconds: float = 30.0, label: str = "") -> dict:
        """Record normal machine audio (recommended 30-60s) from the active source and fit/persist a baseline profile."""
        if not self._connected:
            raise RuntimeError("Audio source is disconnected; connect microphone or Pico before calibration.")
        if machine_type not in self.predictor.machinery_models:
            raise ValueError(f"Unsupported machine profile '{machine_type}'.")
        model_obj, m_meta, m_stats = self.predictor.machinery_models[machine_type]
        if not isinstance(model_obj, (SpikingConvClassifier, SpikingMachineSNN)):
            raise ValueError(f"Baseline calibration requires an SNN model for '{machine_type}'.")

        clips: list[np.ndarray] = []
        deadline = time.monotonic() + max(2.0, float(seconds))
        while time.monotonic() <= deadline:
            with self._ring_lock:
                buf = np.array(self._ring, dtype=np.float32)
            if len(buf) >= self.config.sample_rate:
                win = prepare_audio_window(buf, self.config.sample_rate, self.config.sample_rate, TARGET_SAMPLES)
                if compute_rms_dbfs(win) >= self.config.silence_db_threshold:
                    clips.append(win)
            if time.monotonic() >= deadline and len(clips) >= 2:
                break
            time.sleep(0.5)

        if len(clips) < 2:
            raise RuntimeError("Insufficient active machine audio captured (signal too quiet or stream too short).")

        dt = m_meta.get("decision_thresholds") or {}
        pre = m_meta.get("preprocessing") or {}
        rate_scale = float(dt.get("rate_logit_scale", 5.0 if isinstance(model_obj, SpikingMachineSNN) else 4.0))
        if isinstance(model_obj, SpikingMachineSNN):
            profile = fit_mode2_v3_baseline(
                machine_type=machine_type,
                net=model_obj,
                stats=m_stats,
                normal_clips=clips,
                rate_scale=rate_scale,
                highpass_hz=float(pre.get("highpass_hz", 30.0)),
                target_rms_db=pre.get("target_rms_db", -24.0),
                include_descriptors=bool(pre.get("include_descriptors", True)),
                per_clip_cmn=bool(pre.get("per_clip_cmn", False)),
                supervised_blend=0.50,
                decision_threshold=float(m_meta.get("hybrid_threshold", 0.50)),
                machine_label=label or f"{machine_type} (live calibrated)",
            )
        else:
            profile = fit_normal_baseline(
                machine_type=machine_type,
                net=model_obj,
                stats=m_stats,
                normal_clips=clips,
                rate_scale=rate_scale,
                k_sigma=2.3,
                supervised_blend=0.20,
                machine_label=label or f"{machine_type} (live calibrated)",
            )
        saved_path = profile.save(self.predictor.machinery_baseline_dir)
        self.predictor._load_machinery_models()
        self.set_monitoring_mode("machine", machine_type)
        return {
            "machine_type": machine_type,
            "num_windows": profile.num_calibration_clips,
            "normal_rms_median_db": round(profile.normal_rms_median, 2),
            "dist_threshold": round(profile.dist_threshold, 4),
            "saved_path": str(saved_path),
        }

    def run_single_inference(self) -> tuple[dict, str | None]:
        """Run one SNN + lifecycle step (plus 4-ch GCC-PHAT localization & steered beamforming when active)."""
        if not self._connected:
            out = self.lifecycle.disconnect_output(self._last_error or "Microphone disconnected")
            return out.to_detection_message(), None

        with self._ring_lock:
            buf = np.array(self._ring, dtype=np.float32)
            mc_sr = self._mc_sample_rate
            mc_buf = self._recent_multichannel() if getattr(self._transport, "supports_direction", False) else None

        mtype = None if self.config.machine_type in ("", "none", None) else self.config.machine_type
        t0 = time.perf_counter()

        azimuth: float | None = None
        uncertainty: float | None = None
        loc_confidence: float | None = None
        cls_buf = buf
        if mc_buf is not None and mc_buf.shape[0] >= int(0.25 * mc_sr):
            mc_hp = self._highpass_telemetry(mc_buf[-min(mc_buf.shape[0], 4096) :], mc_sr, multichannel=True)
            if compute_rms_dbfs(mc_hp) >= self.config.silence_db_threshold:
                loc = self._localizer.localize(mc_buf, mc_sr)
                loc_confidence = round(float(loc.confidence), 4)
                azimuth = self._smooth_direction(loc.azimuth_deg, float(loc.confidence), loc.uncertainty_deg)
                uncertainty = loc.uncertainty_deg if azimuth is not None else None
                bf_mono = self._localizer.beamform_mono(
                    mc_buf,
                    mc_sr,
                    azimuth_deg=loc.azimuth_deg,
                    confidence=float(loc.confidence),
                    range_m=loc.steered_range_m,
                )
                if mc_sr != self.config.sample_rate and mc_sr > 0:
                    g = math.gcd(self.config.sample_rate, mc_sr)
                    bf_mono = resample_poly(bf_mono, self.config.sample_rate // g, mc_sr // g).astype(np.float32)
                # Strip sub-80 Hz INMP441 MEMS drift before silence gating & AGC so DC/16 Hz rumble cannot trigger false alerts
                cls_buf = self._highpass_telemetry(bf_mono, self.config.sample_rate, multichannel=False)
            else:
                self._circ_sin = None
                self._circ_cos = None
        else:
            self._circ_sin = None
            self._circ_cos = None

        raw_pred = self.predictor.predict_window(
            cls_buf,
            self.config.sample_rate,
            machine_type=mtype,
            monitoring_mode=self.config.monitoring_mode,
        )
        pred = self._stabilize_event_prediction(raw_pred)
        if pred.category in ("silence", "unavailable") or pred.rms_db < self.config.silence_db_threshold:
            azimuth = None
            uncertainty = None
            loc_confidence = None

        self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out, log_msg = self.lifecycle.step(
            pred,
            azimuth=azimuth,
            uncertainty=uncertainty,
            loc_confidence=loc_confidence,
        )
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
        last_status = 0.0
        while self._running:
            if self._connected:
                msg = self._compute_telemetry()
                if msg is not None:
                    await self._broadcast(msg)
                now = time.monotonic()
                if (now - last_status) >= 1.0 and self._clients:
                    last_status = now
                    await self._broadcast(self.build_status_message())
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

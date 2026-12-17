"""Laptop/USB microphone audio transport via sounddevice (16 kHz mono)."""

import threading
import numpy as np
import sounddevice as sd

from backend.app.devices.transports.base import AudioDeviceInfo, AudioTransport


def list_input_devices() -> list[AudioDeviceInfo]:
    """Return available audio input devices reported by PortAudio/sounddevice."""
    devices = sd.query_devices()
    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None

    out: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        out.append(
            AudioDeviceInfo(
                id=str(idx),
                name=str(dev["name"]),
                channels=int(dev["max_input_channels"]),
                default_samplerate=int(round(float(dev.get("default_samplerate", 16000)))),
                kind="laptop_mic",
                is_default=(idx == default_in),
            )
        )
    return out


class LaptopMicTransport(AudioTransport):
    """Captures mono 16 kHz audio from the laptop microphone via sounddevice."""

    source_kind = "laptop_mic"
    channels = 1
    sample_rate = 16000
    supports_direction = False

    def __init__(self, device_id: int | None = None, sample_rate: int = 16000, blocksize: int = 800):
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._stream: sd.InputStream | None = None
        self._device_name = "Laptop Microphone"
        self._lock = threading.Lock()
        self._stopped = False

    def start(self, on_audio, on_error) -> None:
        self._stopped = False
        devices = list_input_devices()
        if not devices:
            raise RuntimeError("MICROPHONE NOT FOUND")

        if self.device_id is not None:
            matched = [d for d in devices if d.id == str(self.device_id)]
            if not matched:
                raise RuntimeError(f"MICROPHONE NOT FOUND (device {self.device_id})")
            self._device_name = matched[0].name
        else:
            default_devs = [d for d in devices if d.is_default] or devices
            self._device_name = default_devs[0].name

        def _callback(indata, frames, time_info, status):
            if self._stopped:
                return
            if status:
                # Non-fatal overflow/underflow can be logged without crashing
                pass
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            on_audio(mono[:, None])

        try:
            self._stream = sd.InputStream(
                device=self.device_id,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                dtype="float32",
                callback=_callback,
            )
            self._stream.start()
        except Exception as exc:
            msg = str(exc)
            if "Permission" in msg or "access" in msg.lower():
                raise RuntimeError("MICROPHONE PERMISSION DENIED") from exc
            raise RuntimeError(f"MICROPHONE ERROR: {msg}") from exc

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                finally:
                    self._stream = None

    def status_payload(self) -> dict:
        return {
            "device": self._device_name,
            "channels": 1,
            "sample_rate": self.sample_rate,
            "firmware": None,
        }

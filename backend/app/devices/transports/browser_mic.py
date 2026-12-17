"""Browser Web Audio microphone transport streaming PCM frames over WebSocket into the Python SNN backend."""

import math
import threading
import numpy as np
from scipy.signal import resample_poly

from backend.app.devices.transports.base import AudioTransport


class BrowserMicTransport(AudioTransport):
    """
    Receives real mono float32 PCM chunks streamed from the dashboard's selected browser
    microphone over WebSocket, resamples to 16 kHz, and pushes them into the common SNN pipeline.
    """

    source_kind = "browser_mic"
    channels = 1
    sample_rate = 16000
    supports_direction = False

    def __init__(
        self,
        device_name: str = "Browser Microphone",
        orig_sample_rate: int = 48000,
        target_sample_rate: int = 16000,
        input_channels: int = 1,
    ):
        self.device_name = device_name or "Browser Microphone"
        self.orig_sample_rate = max(8000, int(orig_sample_rate))
        self.sample_rate = int(target_sample_rate)
        self.input_channels = max(1, int(input_channels))
        self._on_audio = None
        self._on_error = None
        self._stopped = False
        self._lock = threading.Lock()
        self.chunks_received = 0
        self.samples_received = 0

    def start(self, on_audio, on_error) -> None:
        with self._lock:
            self._stopped = False
            self._on_audio = on_audio
            self._on_error = on_error

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._on_audio = None
            self._on_error = None

    def push_pcm(self, samples: np.ndarray) -> None:
        """Accept raw mono float32 PCM at orig_sample_rate and deliver 16 kHz (N, 1) chunks."""
        with self._lock:
            if self._stopped or self._on_audio is None:
                return
            cb = self._on_audio

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)

        if self.orig_sample_rate != self.sample_rate:
            g = math.gcd(self.sample_rate, self.orig_sample_rate)
            up = self.sample_rate // g
            down = self.orig_sample_rate // g
            if up <= 512 and down <= 1024 and arr.size >= 8:
                arr = resample_poly(arr, up, down).astype(np.float32)
            else:
                out_len = max(1, int(round(arr.size * self.sample_rate / self.orig_sample_rate)))
                xp = np.linspace(0.0, 1.0, arr.size, endpoint=False)
                x = np.linspace(0.0, 1.0, out_len, endpoint=False)
                arr = np.interp(x, xp, arr).astype(np.float32)

        self.chunks_received += 1
        self.samples_received += int(arr.size)
        cb(arr[:, None])

    def status_payload(self) -> dict:
        return {
            "device": f"{self.device_name} (Browser -> SNN)",
            "channels": 1,
            "sample_rate": self.sample_rate,
            "firmware": None,
        }

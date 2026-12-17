"""Deterministic file/array audio transport for reproducible testing without a live mic."""

import pathlib
import threading
import time
import numpy as np
import soundfile as sf

from acoustic_snn.preprocessing.pipeline_transform import prepare_audio_window
from backend.app.devices.transports.base import AudioTransport


class FileAudioTransport(AudioTransport):
    """Streams an audio array or WAV file in chunks through the exact live backend path."""

    source_kind = "file_replay"
    channels = 1
    supports_direction = False

    def __init__(
        self,
        signal_or_path: np.ndarray | pathlib.Path | str,
        sample_rate: int = 16000,
        chunk_samples: int = 800,
        realtime: bool = False,
    ):
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.realtime = realtime
        if isinstance(signal_or_path, (str, pathlib.Path)):
            sig, sr = sf.read(str(signal_or_path), dtype="float32", always_2d=False)
            if sig.ndim > 1:
                sig = sig.mean(axis=1)
            self._signal = prepare_audio_window(sig, int(sr), sample_rate, len(sig))
            self._label = pathlib.Path(signal_or_path).name
        else:
            self._signal = np.asarray(signal_or_path, dtype=np.float32).reshape(-1)
            self._label = "TEST AUDIO STREAM"
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, on_audio, on_error) -> None:
        self._stop_evt.clear()

        def _run():
            try:
                for start in range(0, len(self._signal), self.chunk_samples):
                    if self._stop_evt.is_set():
                        return
                    chunk = self._signal[start : start + self.chunk_samples]
                    on_audio(chunk[:, None])
                    if self.realtime:
                        time.sleep(len(chunk) / self.sample_rate)
            except Exception as exc:
                on_error(str(exc))

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def status_payload(self) -> dict:
        return {
            "device": self._label,
            "channels": 1,
            "sample_rate": self.sample_rate,
            "firmware": None,
        }

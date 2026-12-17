"""Abstract audio source interface shared by laptop mic, test file, and future Pico USB CDC."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class AudioDeviceInfo:
    id: str
    name: str
    channels: int
    default_samplerate: int
    kind: str  # "laptop_mic" | "pico_usb_cdc" | "file_replay"
    is_default: bool = False


class AudioTransport(ABC):
    """Unified audio acquisition interface so laptop mono and future 4-ch Pico share one backend."""

    source_kind: str = "unknown"
    channels: int = 1
    sample_rate: int = 16000
    supports_direction: bool = False

    @abstractmethod
    def start(self, on_audio, on_error) -> None:
        """Start streaming float32 chunks of shape (samples, channels) to on_audio(chunk)."""

    @abstractmethod
    def stop(self) -> None:
        """Stop acquisition and release hardware handles."""

    @abstractmethod
    def status_payload(self) -> dict:
        """Return hardware metadata dictionary for status WebSocket frames."""

"""Backend application configuration."""

from dataclasses import dataclass
import os


@dataclass
class BackendConfig:
    host: str = os.getenv("BACKEND_HOST", "127.0.0.1")
    port: int = int(os.getenv("BACKEND_PORT", "8765"))
    sample_rate: int = 16000
    window_sec: float = 2.0
    hop_sec: float = float(os.getenv("BACKEND_HOP_SEC", "0.25"))
    telemetry_hz: float = 20.0
    silence_db_threshold: float = float(os.getenv("SILENCE_DB_THRESHOLD", "-52.0"))
    unknown_confidence_threshold: float = float(os.getenv("UNKNOWN_CONFIDENCE_THRESHOLD", "0.35"))
    unknown_margin_threshold: float = float(os.getenv("UNKNOWN_MARGIN_THRESHOLD", "0.06"))
    confirm_windows: int = int(os.getenv("EVENT_CONFIRM_WINDOWS", "2"))
    clear_windows: int = int(os.getenv("EVENT_CLEAR_WINDOWS", "6"))
    monitoring_mode: str = os.getenv("MONITORING_MODE", "alarm_siren")  # "alarm_siren" | "machine"
    machine_type: str = os.getenv("MACHINE_TYPE", "pump")  # "fan", "pump" when monitoring_mode == "machine"
    mic_device_id: int | None = None

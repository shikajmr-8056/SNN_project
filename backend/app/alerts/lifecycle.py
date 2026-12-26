"""Event confirmation, persistence, clearing, and disconnect lifecycle manager."""

from dataclasses import dataclass, field
import time
from typing import Literal

from acoustic_snn.inference.predictor import PredictionResult


AlertKind = Literal["alarm", "siren", "machinery_abnormal"]


@dataclass
class LifecycleOutput:
    """Structured event & alert state emitted to WebSocket clients."""

    category: str                  # wire category: alarm | siren | machinery | background | silence | unknown | unavailable
    display_label: str             # human-readable headline matching active categories
    confidence: float | None       # uncalibrated score
    scores_calibrated: bool
    rms_db: float
    spike_rate_hz: float | None
    machine_type: str | None
    machine_condition: str | None  # normal | abnormal | unavailable | None
    anomaly_score: float | None
    anomaly_threshold: float | None
    alert_active: bool
    alert_id: str | None
    alert_severity: str | None     # info | warning | high | None
    alert_state: str               # idle | monitoring | active | resolved | unavailable
    hardware_connected: bool
    model_ready: bool
    azimuth: float | None          # None for mono laptop microphone
    uncertainty: float | None = None
    loc_confidence: float | None = None
    secondary_events: list[dict] = field(default_factory=list)
    class_scores: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_detection_message(self) -> dict:
        """
        Produce WebSocket 'detection' JSON frame compatible with frontend/src/sonar/types.ts
        while carrying extended condition/lifecycle fields.
        """
        # Map backend category into frontend wire enum:
        # ("alarm" | "siren" | "machinery" | "unknown" | "silence")
        wire_cat = self.category
        if wire_cat == "background":
            wire_cat = "silence"
        elif wire_cat == "unavailable":
            wire_cat = "unknown"

        return {
            "type": "detection",
            "schema_version": 2,
            "category": wire_cat,
            "raw_category": self.category,
            "display_label": self.display_label,
            "confidence": self.confidence,
            "scores_calibrated": self.scores_calibrated,
            "azimuth": self.azimuth,
            "uncertainty": self.uncertainty,
            "loc_confidence": self.loc_confidence,
            "intensity_db": self.rms_db,
            "spike_rate": self.spike_rate_hz,
            "machine_type": self.machine_type,
            "machine_condition": self.machine_condition,
            "anomaly_score": self.anomaly_score,
            "anomaly_threshold": self.anomaly_threshold,
            "alert_active": self.alert_active,
            "alert_id": self.alert_id,
            "alert_severity": self.alert_severity,
            "alert_state": self.alert_state,
            "hardware_connected": self.hardware_connected,
            "model_ready": self.model_ready,
            "secondary_events": self.secondary_events,
            "class_scores": self.class_scores,
            "reason": self.reason,
        }


def _is_alertable(pred: PredictionResult) -> tuple[bool, str | None]:
    if not pred.model_ready or pred.category is None:
        return False, None
    if pred.category in ("alarm", "siren"):
        return True, "high"
    if pred.category == "machinery" and pred.machine_condition == "abnormal":
        return True, "warning"
    return False, None


def _display_label_for(pred: PredictionResult) -> str:
    if not pred.model_ready:
        if pred.category == "machinery" and pred.machine_condition == "unavailable":
            return "Unsupported / unknown machine"
        return "Model not ready"
    if pred.category == "alarm":
        return "Alarm detected"
    if pred.category == "siren":
        return "Siren detected"
    if pred.category == "machinery":
        if pred.machine_condition == "normal":
            m = f" ({pred.machine_type})" if pred.machine_type else ""
            return f"Normal operation{m}"
        if pred.machine_condition == "abnormal":
            return "Possible abnormal machine sound"
        if pred.machine_condition == "inactive":
            return "Machine inactive"
        if pred.machine_condition == "calibration_required":
            return "Calibration required"
        if pred.machine_condition == "unknown":
            return "Unknown or unsupported sound"
        return "Machine condition unavailable"
    if pred.category in ("background", "silence"):
        return "Monitoring — no target event"
    return "Unknown / uncertain"


class EventLifecycleManager:
    """
    Hysteresis & lifecycle state machine:
      - Requires `confirm_windows` consecutive detections before activating an alert.
      - Keeps alert active while detections persist.
      - Requires `clear_windows` consecutive non-alert windows before resolving.
      - Never triggers a fault alert for normal or unavailable machinery.
      - Reports 'Monitoring unavailable' on hardware/backend disconnect.
    """

    def __init__(
        self,
        confirm_windows: int = 2,
        clear_windows: int = 4,
    ):
        self.confirm_windows = max(1, confirm_windows)
        self.clear_windows = max(1, clear_windows)
        self._pending_cat: str | None = None
        self._pending_count: int = 0
        self._active_alert_id: str | None = None
        self._active_cat: str | None = None
        self._active_severity: str | None = None
        self._miss_count: int = 0
        self._seq: int = 0

    def reset(self) -> None:
        self._pending_cat = None
        self._pending_count = 0
        self._active_alert_id = None
        self._active_cat = None
        self._active_severity = None
        self._miss_count = 0

    def step(
        self,
        pred: PredictionResult,
        azimuth: float | None = None,
        uncertainty: float | None = None,
        loc_confidence: float | None = None,
    ) -> tuple[LifecycleOutput, str | None]:
        """Process one window prediction; returns (LifecycleOutput, optional_log_message)."""
        alertable, severity = _is_alertable(pred)
        log_msg: str | None = None

        if alertable and pred.category is not None:
            needed = self.confirm_windows
            key = f"{pred.category}:{pred.machine_condition or ''}"

            if self._active_alert_id is not None and self._active_cat == key:
                # Active alert continues — reset miss counter, do not spawn duplicate alert
                self._miss_count = 0
                self._pending_cat = None
                self._pending_count = 0
                alert_state = "active"
            else:
                if self._pending_cat == key:
                    self._pending_count += 1
                else:
                    self._pending_cat = key
                    self._pending_count = 1

                if self._pending_count >= needed:
                    self._seq += 1
                    self._active_alert_id = f"EVT_{self._seq:04d}"
                    self._active_cat = key
                    self._active_severity = severity
                    self._miss_count = 0
                    self._pending_cat = None
                    self._pending_count = 0
                    alert_state = "active"
                    log_msg = f"ALERT ACTIVE [{self._active_alert_id}]: {_display_label_for(pred)}"
                else:
                    # Keep alert_state aligned with whether an alert is actually active
                    alert_state = "active" if self._active_alert_id else "monitoring"
        else:
            self._pending_cat = None
            self._pending_count = 0
            if self._active_alert_id is not None:
                self._miss_count += 1
                if self._miss_count >= self.clear_windows:
                    ended_id = self._active_alert_id
                    ended_cat = self._active_cat
                    self._active_alert_id = None
                    self._active_cat = None
                    self._active_severity = None
                    self._miss_count = 0
                    alert_state = "resolved"
                    log_msg = f"ALERT RESOLVED [{ended_id}]: {ended_cat} ended"
                else:
                    alert_state = "active"
            else:
                alert_state = "monitoring" if pred.model_ready else "unavailable"

        out = LifecycleOutput(
            category=pred.category if pred.category is not None else "unknown",
            display_label=_display_label_for(pred),
            confidence=pred.score,
            scores_calibrated=pred.scores_calibrated,
            rms_db=pred.rms_db,
            spike_rate_hz=pred.spike_rate_hz,
            machine_type=pred.machine_type,
            machine_condition=pred.machine_condition,
            anomaly_score=pred.anomaly_score,
            anomaly_threshold=pred.anomaly_threshold,
            alert_active=self._active_alert_id is not None,
            alert_id=self._active_alert_id,
            alert_severity=self._active_severity,
            alert_state=alert_state,
            hardware_connected=True,
            model_ready=pred.model_ready,
            azimuth=azimuth,
            uncertainty=uncertainty,
            loc_confidence=loc_confidence,
            secondary_events=pred.secondary_events,
            class_scores=pred.class_scores,
            reason=pred.reason,
        )
        return out, log_msg

    def disconnect_output(self, reason: str = "Audio source disconnected") -> LifecycleOutput:
        """Emit explicit unavailable state without claiming any ongoing alarm stopped."""
        return LifecycleOutput(
            category="unavailable",
            display_label="Monitoring unavailable",
            confidence=None,
            scores_calibrated=False,
            rms_db=-120.0,
            spike_rate_hz=None,
            machine_type=None,
            machine_condition="unavailable",
            anomaly_score=None,
            anomaly_threshold=None,
            alert_active=self._active_alert_id is not None,
            alert_id=self._active_alert_id,
            alert_severity=self._active_severity,
            alert_state="unavailable",
            hardware_connected=False,
            model_ready=False,
            azimuth=None,
            reason=reason,
        )

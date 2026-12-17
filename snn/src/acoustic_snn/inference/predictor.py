"""Unified live/offline SNN event + machinery condition predictor with model validation."""

from dataclasses import asdict, dataclass, field
import json
import pathlib
import numpy as np
import torch

from acoustic_snn.networks.lif_model import LIFClassifier, get_spike_rate
from acoustic_snn.networks.machinery_ae import MachineryAnomalyAutoencoder
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier, SpikingSpectroTemporalSNN
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    compute_rms_dbfs,
    extract_log_mel_delta_features,
    extract_log_mel_features,
    prepare_audio_window,
    score_spike_outputs,
    stack_context_frames,
    waveform_to_spikes,
)
from acoustic_snn.utils.config import (
    BETA,
    EVENT_4CLS_MODEL_DIR,
    EVENT_CLASS_NAMES,
    EVENT_PRIORITY_MODEL_DIR,
    HOP_LENGTH,
    LIVE_STEPS_PER_FRAME,
    MACHINERY_LOGMEL_MODELS_DIR,
    MACHINERY_MODELS_DIR,
    MACHINERY_SNN_MODELS_DIR,
    N_FFT,
    N_MFCC,
    PRIORITY_CLASS_NAMES,
    SAMPLE_RATE,
    SILENCE_DB_THRESHOLD,
    TARGET_SAMPLES,
    UNKNOWN_CONFIDENCE_THRESHOLD,
    UNKNOWN_MARGIN_THRESHOLD,
)


@dataclass
class PredictionResult:
    model_ready: bool
    category: str | None  # alarm | siren | machinery | background | silence | unknown | None
    score: float | None   # Uncalibrated rate-normalized score share in [0, 1]
    scores_calibrated: bool
    rms_db: float
    spike_rate_hz: float | None
    machine_type: str | None
    machine_condition: str | None  # normal | abnormal | unavailable | None
    anomaly_score: float | None
    anomaly_threshold: float | None
    reason: str
    multi_label_supported: bool = False
    secondary_events: list[dict] = field(default_factory=list)
    class_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class EventPredictor:
    """Loads validated event SNN and per-machine anomaly models for single-path inference."""

    def __init__(
        self,
        event_model_dir: pathlib.Path | None = None,
        machinery_models_dir: pathlib.Path | None = None,
        silence_db_threshold: float = SILENCE_DB_THRESHOLD,
        unknown_confidence_threshold: float = UNKNOWN_CONFIDENCE_THRESHOLD,
        unknown_margin_threshold: float = UNKNOWN_MARGIN_THRESHOLD,
    ):
        if event_model_dir is not None:
            self.event_model_dir = pathlib.Path(event_model_dir)
        elif (EVENT_PRIORITY_MODEL_DIR / "weights.pt").is_file() and (EVENT_PRIORITY_MODEL_DIR / "metadata.json").is_file():
            self.event_model_dir = EVENT_PRIORITY_MODEL_DIR
        else:
            self.event_model_dir = EVENT_4CLS_MODEL_DIR
        if machinery_models_dir is not None:
            self.machinery_models_dir = pathlib.Path(machinery_models_dir)
        elif MACHINERY_SNN_MODELS_DIR.is_dir():
            self.machinery_models_dir = MACHINERY_SNN_MODELS_DIR
        elif MACHINERY_LOGMEL_MODELS_DIR.is_dir():
            self.machinery_models_dir = MACHINERY_LOGMEL_MODELS_DIR
        else:
            self.machinery_models_dir = MACHINERY_MODELS_DIR
        self.silence_db_threshold = silence_db_threshold
        self.unknown_confidence_threshold = unknown_confidence_threshold
        self.unknown_margin_threshold = unknown_margin_threshold

        self.event_model: LIFClassifier | SpikingConvClassifier | None = None
        self.event_meta: dict | None = None
        self.event_stats: NormalizationStats | None = None
        self.event_class_names: list[str] = []
        self.event_feature_type: str = "mfcc"
        self.event_steps_per_frame: int = LIVE_STEPS_PER_FRAME
        self.event_rate_scale: float = 3.5
        self.model_error: str | None = None

        self.machinery_models: dict[str, tuple[object, dict, NormalizationStats]] = {}
        self.machinery_errors: dict[str, str] = {}
        self.machinery_statuses: dict[str, str] = {}

        self.reload()

    def reload(self) -> None:
        self._load_event_model()
        self._load_machinery_models()

    def _load_event_model(self) -> None:
        self.event_model = None
        self.event_meta = None
        self.event_stats = None
        self.event_class_names = []
        self.model_error = None

        meta_path = self.event_model_dir / "metadata.json"
        weights_path = self.event_model_dir / "weights.pt"
        if not meta_path.is_file() or not weights_path.is_file():
            self.model_error = "Trained event SNN checkpoint not found."
            return

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pre = meta["preprocessing"]
            mc = meta["model_config"]
            arch = str(mc.get("architecture", "LIFClassifier"))
            class_names = list(meta["class_names"])

            if "impact" in class_names:
                self.model_error = (
                    f"Incompatible event model classes {class_names}; "
                    "legacy 5-class checkpoints with 'impact' are not active."
                )
                return

            if arch in ("SpikingConvClassifier", "SpikingSpectroTemporalSNN"):
                if int(pre["sample_rate"]) != SAMPLE_RATE:
                    self.model_error = "Incompatible event model preprocessing sample_rate."
                    return
                if class_names not in (PRIORITY_CLASS_NAMES, EVENT_CLASS_NAMES):
                    self.model_error = f"Incompatible event model classes {class_names}."
                    return
                in_ch = int(mc.get("in_channels", int(mc.get("n_mels", 64)) * 2))
                stats = NormalizationStats.from_dict(meta["normalization"])
                if stats.mean.shape[0] != in_ch or stats.std.shape[0] != in_ch:
                    self.model_error = "Incompatible normalization statistics shape."
                    return
                if arch == "SpikingSpectroTemporalSNN":
                    model = SpikingSpectroTemporalSNN(
                        n_mels=int(mc.get("n_mels", 64)),
                        base_channels=int(mc.get("base_channels", 32)),
                        output_size=int(mc["output_size"]),
                        beta=float(mc.get("beta", BETA)),
                    )
                else:
                    model = SpikingConvClassifier(
                        in_channels=in_ch,
                        hidden_channels=int(mc["hidden_channels"]),
                        output_size=int(mc["output_size"]),
                        beta=float(mc.get("beta", BETA)),
                    )
                state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
                model.load_state_dict(state_dict)
                model.eval()
                self.event_model = model
                self.event_meta = meta
                self.event_stats = stats
                self.event_class_names = class_names
                self.event_feature_type = str(pre.get("feature_type", "log_mel_delta"))
                dt = meta.get("decision_thresholds") or {}
                self.event_rate_scale = float(dt.get("rate_logit_scale", 4.0))
                self.unknown_confidence_threshold = float(dt.get("unknown_confidence_threshold", self.unknown_confidence_threshold))
                self.unknown_margin_threshold = float(dt.get("unknown_margin_threshold", self.unknown_margin_threshold))
                return

            if (
                int(pre["sample_rate"]) != SAMPLE_RATE
                or int(pre["n_mfcc"]) != N_MFCC
                or int(pre["n_fft"]) != N_FFT
                or int(pre["hop_length"]) != HOP_LENGTH
            ):
                self.model_error = "Incompatible event model preprocessing parameters."
                return

            if int(mc["input_size"]) != N_MFCC or int(mc["output_size"]) != len(class_names):
                self.model_error = "Incompatible event model input/output dimensions."
                return
            if class_names != EVENT_CLASS_NAMES or int(mc["output_size"]) != len(EVENT_CLASS_NAMES):
                self.model_error = (
                    f"Incompatible event model classes {class_names} (expected {EVENT_CLASS_NAMES}); "
                    "legacy 5-class checkpoints with 'impact' are not active."
                )
                return

            stats = NormalizationStats.from_dict(meta["normalization"])
            if stats.mean.shape[0] != N_MFCC or stats.std.shape[0] != N_MFCC:
                self.model_error = "Incompatible normalization statistics shape."
                return

            model = LIFClassifier(
                input_size=int(mc["input_size"]),
                hidden_size=int(mc["hidden_size"]),
                output_size=int(mc["output_size"]),
                beta=float(mc.get("beta", BETA)),
            )
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()

            self.event_model = model
            self.event_meta = meta
            self.event_stats = stats
            self.event_class_names = class_names
            self.event_feature_type = "mfcc"
            self.event_steps_per_frame = int(pre.get("steps_per_frame", LIVE_STEPS_PER_FRAME))
            dt = meta.get("decision_thresholds") or {}
            self.event_rate_scale = float(dt.get("rate_logit_scale", 3.5))
        except Exception as exc:
            self.event_model = None
            self.model_error = f"Failed to load event SNN model: {exc}"

    def _load_machinery_models(self) -> None:
        self.machinery_models.clear()
        self.machinery_errors.clear()
        self.machinery_statuses.clear()
        if not self.machinery_models_dir.is_dir():
            return
        for sub in sorted(self.machinery_models_dir.iterdir()):
            if not sub.is_dir():
                continue
            mtype = sub.name
            meta_path = sub / "metadata.json"
            weights_path = sub / "weights.pt"
            if not meta_path.is_file() or not weights_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                pre = meta["preprocessing"]
                ftype = pre.get("feature_type", "mfcc")
                if int(pre["sample_rate"]) != SAMPLE_RATE:
                    self.machinery_errors[mtype] = "Incompatible machinery sample_rate."
                    continue
                if ftype == "mfcc" and int(pre["n_mfcc"]) != N_MFCC:
                    self.machinery_errors[mtype] = "Incompatible machinery n_mfcc."
                    continue
                mc = meta["model_config"]
                stats = NormalizationStats.from_dict(meta["normalization"])
                arch = str(mc.get("architecture", "MachineryAnomalyAutoencoder"))
                if arch == "SpikingSpectroTemporalSNN":
                    net = SpikingSpectroTemporalSNN(
                        n_mels=int(mc.get("n_mels", 64)),
                        base_channels=int(mc.get("base_channels", 32)),
                        output_size=int(mc["output_size"]),
                        beta=float(mc.get("beta", BETA)),
                    )
                    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
                    net.eval()
                    self.machinery_models[mtype] = (net, meta, stats)
                    self.machinery_statuses[mtype] = str(meta.get("profile_status", "validated"))
                elif arch == "SpikingConvClassifier":
                    net = SpikingConvClassifier(
                        in_channels=int(mc["in_channels"]),
                        hidden_channels=int(mc["hidden_channels"]),
                        output_size=int(mc["output_size"]),
                        beta=float(mc.get("beta", BETA)),
                    )
                    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
                    net.eval()
                    self.machinery_models[mtype] = (net, meta, stats)
                    self.machinery_statuses[mtype] = str(meta.get("profile_status", "validated"))
                else:
                    ae = MachineryAnomalyAutoencoder(
                        input_dim=int(mc["input_dim"]),
                        latent_dim=int(mc["latent_dim"]),
                        hidden_dim=int(mc["hidden_dim"]) if "hidden_dim" in mc else None,
                    )
                    ae.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
                    ae.eval()
                    self.machinery_models[mtype] = (ae, meta, stats)
                    self.machinery_statuses[mtype] = str(meta.get("profile_status", "legacy_ae"))
            except Exception as exc:
                self.machinery_errors[mtype] = f"Failed to load {mtype} model: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.event_model is not None and self.event_stats is not None

    @property
    def supported_machine_types(self) -> list[str]:
        return sorted(self.machinery_models.keys())

    def _predict_machinery_only(
        self,
        clip: np.ndarray,
        rms_db: float,
        machine_type: str | None,
    ) -> PredictionResult:
        """Direct Mode 2 machinery SNN/anomaly inference (not gated by alarm/siren classifier)."""
        if not machine_type or machine_type not in self.machinery_models:
            return PredictionResult(
                model_ready=False,
                category="machinery",
                score=None,
                scores_calibrated=False,
                rms_db=rms_db,
                spike_rate_hz=None,
                machine_type=machine_type,
                machine_condition="unavailable",
                anomaly_score=None,
                anomaly_threshold=None,
                reason=f"Unsupported or missing model for machine '{machine_type or 'none'}'.",
            )

        model_obj, m_meta, m_stats = self.machinery_models[machine_type]
        m_pre = m_meta["preprocessing"]
        dt = m_meta.get("decision_thresholds") or {}
        rate_scale = float(dt.get("rate_logit_scale", 4.0))
        threshold = float(m_meta["threshold"])
        profile_status = str(m_meta.get("profile_status", "validated"))
        clip_duration_sec = TARGET_SAMPLES / SAMPLE_RATE

        if isinstance(model_obj, (SpikingConvClassifier, SpikingSpectroTemporalSNN)):
            feat = extract_log_mel_delta_features(
                clip,
                SAMPLE_RATE,
                n_mels=int(m_pre.get("n_mels", 64)),
                n_fft=int(m_pre.get("n_fft", N_FFT)),
                hop_length=int(m_pre.get("hop_length", 512)),
                target_frames=int(m_pre.get("target_frames", 62)),
            )
            z = np.clip((feat - m_stats.mean) / m_stats.std, -8.0, 8.0).astype(np.float32)
            x = torch.from_numpy(z).unsqueeze(0)
            with torch.no_grad():
                spk_out, mem_out = model_obj(x)
                probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_scale).squeeze(0)
            scores = probs.cpu().numpy()
            normal_score = float(scores[0])
            abnormal_score = float(scores[1])
            condition = "abnormal" if abnormal_score >= threshold else "normal"
            mean_rate = get_spike_rate(spk_out) * (spk_out.shape[0] / clip_duration_sec)
            return PredictionResult(
                model_ready=True,
                category="machinery",
                score=max(normal_score, abnormal_score),
                scores_calibrated=False,
                rms_db=rms_db,
                spike_rate_hz=float(mean_rate),
                machine_type=machine_type,
                machine_condition=condition,
                anomaly_score=abnormal_score,
                anomaly_threshold=threshold,
                reason=f"Machine {machine_type} ({profile_status}) SNN condition={condition}",
                class_scores={"normal": round(normal_score, 4), "abnormal": round(abnormal_score, 4)},
            )

        # Legacy MachineryAnomalyAutoencoder path
        assert isinstance(model_obj, MachineryAnomalyAutoencoder)
        if m_pre.get("feature_type", "mfcc") == "log_mel_context":
            spec = extract_log_mel_features(
                clip,
                SAMPLE_RATE,
                n_mels=int(m_pre.get("n_mels", 64)),
                n_fft=int(m_pre.get("n_fft", N_FFT)),
                hop_length=int(m_pre.get("hop_length", HOP_LENGTH)),
            )
            z_spec = (spec - m_stats.mean) / m_stats.std
            frames = stack_context_frames(z_spec, int(m_pre.get("context_frames", 5)))
            anomaly_score = model_obj.anomaly_score(frames)
        else:
            from acoustic_snn.preprocessing.pipeline_transform import extract_mfcc_features
            mfcc = extract_mfcc_features(clip, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
            z_mfcc = (mfcc - m_stats.mean) / m_stats.std
            anomaly_score = model_obj.anomaly_score(z_mfcc)
        condition = "abnormal" if anomaly_score > threshold else "normal"
        return PredictionResult(
            model_ready=True,
            category="machinery",
            score=None,
            scores_calibrated=False,
            rms_db=rms_db,
            spike_rate_hz=None,
            machine_type=machine_type,
            machine_condition=condition,
            anomaly_score=anomaly_score,
            anomaly_threshold=threshold,
            reason=f"Machine {machine_type} legacy AE condition={condition} (not an SNN)",
        )

    def predict_window(
        self,
        signal: np.ndarray,
        sample_rate: int,
        machine_type: str | None = None,
        monitoring_mode: str = "alarm_siren",
    ) -> PredictionResult:
        """Run unified preprocessing + SNN event inference (Mode 1) or machinery condition SNN (Mode 2)."""
        clip = prepare_audio_window(signal, sample_rate, SAMPLE_RATE, TARGET_SAMPLES)
        rms_db = compute_rms_dbfs(clip)

        if rms_db < self.silence_db_threshold:
            return PredictionResult(
                model_ready=self.is_ready if monitoring_mode != "machine" else bool(machine_type and machine_type in self.machinery_models),
                category="silence",
                score=None,
                scores_calibrated=False,
                rms_db=rms_db,
                spike_rate_hz=0.0 if self.is_ready else None,
                machine_type=machine_type,
                machine_condition=None,
                anomaly_score=None,
                anomaly_threshold=None,
                reason="Signal below silence threshold",
            )

        if monitoring_mode == "machine":
            return self._predict_machinery_only(clip, rms_db, machine_type)

        if not self.is_ready:
            return PredictionResult(
                model_ready=False,
                category=None,
                score=None,
                scores_calibrated=False,
                rms_db=rms_db,
                spike_rate_hz=None,
                machine_type=machine_type,
                machine_condition=None,
                anomaly_score=None,
                anomaly_threshold=None,
                reason=self.model_error or "Model not ready",
            )

        assert self.event_model is not None and self.event_stats is not None
        mfcc = None
        if isinstance(self.event_model, (SpikingConvClassifier, SpikingSpectroTemporalSNN)):
            pre = (self.event_meta or {}).get("preprocessing", {})
            feat = extract_log_mel_delta_features(
                clip,
                SAMPLE_RATE,
                n_mels=int(pre.get("n_mels", 64)),
                n_fft=int(pre.get("n_fft", N_FFT)),
                hop_length=int(pre.get("hop_length", 512)),
                target_frames=int(pre.get("target_frames", 62)),
            )
            z = np.clip((feat - self.event_stats.mean) / self.event_stats.std, -8.0, 8.0).astype(np.float32)
            x = torch.from_numpy(z).unsqueeze(0)  # (1, 128, 62)
        else:
            spikes, _, mfcc = waveform_to_spikes(
                clip,
                SAMPLE_RATE,
                self.event_stats,
                steps_per_frame=self.event_steps_per_frame,
                deterministic=True,
            )
            x = spikes.unsqueeze(1)  # (steps, 1, N_MFCC)

        with torch.no_grad():
            spk_out, mem_out = self.event_model(x)
            probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=self.event_rate_scale).squeeze(0)

        scores = probs.cpu().numpy()
        class_scores = {
            name: round(float(scores[i]), 4)
            for i, name in enumerate(self.event_class_names)
        }
        order = np.argsort(-scores)
        top1_idx = int(order[0])
        top1_score = float(scores[top1_idx])
        top2_score = float(scores[int(order[1])]) if len(order) > 1 else 0.0
        top1_label = self.event_class_names[top1_idx]
        margin = top1_score - top2_score

        # Average spike rate across output neurons (spikes/neuron/second over 2 s clip)
        clip_duration_sec = TARGET_SAMPLES / SAMPLE_RATE
        mean_rate = get_spike_rate(spk_out) * (spk_out.shape[0] / clip_duration_sec)

        if top1_score < self.unknown_confidence_threshold or margin < self.unknown_margin_threshold:
            return PredictionResult(
                model_ready=True,
                category="unknown",
                score=top1_score,
                scores_calibrated=False,
                rms_db=rms_db,
                spike_rate_hz=float(mean_rate),
                machine_type=machine_type,
                machine_condition=None,
                anomaly_score=None,
                anomaly_threshold=None,
                reason=f"Low uncalibrated score/margin (top={top1_label}:{top1_score:.2f}, margin={margin:.2f})",
                class_scores=class_scores,
            )

        machine_condition = None
        anomaly_score = None
        anomaly_threshold = None

        if top1_label == "machinery":
            if machine_type and machine_type in self.machinery_models:
                m_res = self._predict_machinery_only(clip, rms_db, machine_type)
                machine_condition = m_res.machine_condition
                anomaly_score = m_res.anomaly_score
                anomaly_threshold = m_res.anomaly_threshold
            else:
                machine_condition = "unavailable"

        return PredictionResult(
            model_ready=True,
            category=top1_label,
            score=top1_score,
            scores_calibrated=False,
            rms_db=rms_db,
            spike_rate_hz=float(mean_rate),
            machine_type=machine_type,
            machine_condition=machine_condition,
            anomaly_score=anomaly_score,
            anomaly_threshold=anomaly_threshold,
            reason=f"Classified as {top1_label}",
            class_scores=class_scores,
        )

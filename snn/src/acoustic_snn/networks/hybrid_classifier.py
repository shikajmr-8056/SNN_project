"""Hybrid Pretrained-YAMNet + Spiking Neural Network classifier and YAMNet reference probe."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
import torch.nn.functional as F

from acoustic_snn.networks.spiking_cnn import SpikingSpectroTemporalSNN


def normalize_active_waveform_rms(
    clip: np.ndarray,
    target_rms_db: float = -20.0,
    gate_rms_db: float = -54.0,
    max_gain_db: float = 22.0,
    min_gain_db: float = -12.0,
) -> np.ndarray:
    """
    Bounded automatic gain normalization for active acoustic windows.

    Leaves electronic silence (`rms_db < gate_rms_db`) untouched so noise floors
    are never amplified into false detections, while bringing quiet indoor/Pico
    events (`-45..-25 dBFS`) into a consistent loudness range with soft peak limiting.
    """
    wav = np.asarray(clip, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(wav)) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-9))
    if rms_db < gate_rms_db:
        return wav
    gain_db = float(np.clip(target_rms_db - rms_db, min_gain_db, max_gain_db))
    scale = float(10.0 ** (gain_db / 20.0))
    scaled = wav * scale
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > 0.95:
        scaled = np.tanh(scaled / 0.95) * 0.95
    return scaled.astype(np.float32, copy=False)


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-1 Expected Calibration Error (ECE) over probability bins."""
    if len(y_true) == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def fit_temperature_scaling(val_logits: torch.Tensor, val_targets: torch.Tensor) -> float:
    """Fit scalar temperature `T > 0` minimizing validation NLL (cross-entropy)."""
    if val_logits.numel() == 0:
        return 1.0
    res = minimize_scalar(
        lambda t: float(F.cross_entropy(val_logits / float(t), val_targets).item()),
        bounds=(0.35, 6.0),
        method="bounded",
    )
    return round(float(res.x), 4)


@dataclass
class HybridForwardResult:
    """Detailed outputs from `SpikingSemanticFusion` / `HybridSnnYamnetClassifier`."""

    fused_logits: torch.Tensor       # (B, C)
    calibrated_probs: torch.Tensor   # (B, C)
    snn_logits: torch.Tensor         # (B, C)
    ym_logits: torch.Tensor          # (B, C)
    alpha_snn: torch.Tensor          # (B,) effective SNN blend weight in [0.25, 0.80]
    snn_spk_out: torch.Tensor | None = None
    snn_mem_out: torch.Tensor | None = None
    presence_logits: torch.Tensor | None = None  # (B, 2) independent [alarm_present, siren_present]
    presence_probs: torch.Tensor | None = None   # (B, 2) calibrated sigmoid probabilities


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    gamma: float = 1.5,
    label_smoothing: float = 0.02,
) -> torch.Tensor:
    """Class-weighted Focal Cross-Entropy to boost hard emergency recall without extreme overfitting."""
    ce_raw = F.cross_entropy(logits, targets, reduction="none", label_smoothing=label_smoothing)
    with torch.no_grad():
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-4, max=1.0)
        focal_mod = (1.0 - pt) ** float(gamma)
    w = class_weights[targets] if class_weights is not None else 1.0
    return torch.mean(w * focal_mod * ce_raw)


class YamnetProbeClassifier(nn.Module):
    """YAMNet-only reference classifier operating on `(yamnet_emb, yamnet_group)`."""

    def __init__(self, emb_dim: int = 1024, group_dim: int = 9, output_size: int = 3, dropout: float = 0.35):
        super().__init__()
        self.emb_norm = nn.LayerNorm(emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + group_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, output_size),
        )
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, yamnet_emb: torch.Tensor, yamnet_group: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.emb_norm(yamnet_emb), yamnet_group], dim=1)
        return self.mlp(h)

    def calibrated_probs(self, yamnet_emb: torch.Tensor, yamnet_group: torch.Tensor) -> torch.Tensor:
        logits = self.forward(yamnet_emb, yamnet_group)
        return F.softmax(logits / self.temperature.clamp(min=0.25, max=10.0), dim=1)


class SpikingSemanticFusion(nn.Module):
    """
    Calibrated cross-modal fusion combining:
      1. `SpikingSpectroTemporalSNN` spike-rate logits + hidden `lif1` firing-rate embedding.
      2. Frozen pretrained `YAMNetTorch` 1024-dim semantic embedding + 9 AudioSet group priors.

    The SNN blend weight `alpha_snn` is constrained to `[0.25, 0.80]` so the spiking network
    always remains an active decision contributor rather than being bypassed.
    """

    def __init__(
        self,
        lif_hidden_dim: int = 96,
        emb_dim: int = 1024,
        group_dim: int = 9,
        output_size: int = 3,
        dropout: float = 0.30,
        min_snn_weight: float = 0.25,
        max_snn_weight: float = 0.80,
        enable_presence_head: bool = False,
    ):
        super().__init__()
        self.lif_hidden_dim = int(lif_hidden_dim)
        self.emb_dim = int(emb_dim)
        self.group_dim = int(group_dim)
        self.output_size = int(output_size)
        self.min_snn_weight = float(min_snn_weight)
        self.max_snn_weight = float(max_snn_weight)
        self.enable_presence_head = bool(enable_presence_head)

        self.snn_feat_net = nn.Sequential(
            nn.LayerNorm(self.lif_hidden_dim),
            nn.Linear(self.lif_hidden_dim, 48),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.snn_res_head = nn.Linear(48, self.output_size)

        self.emb_norm = nn.LayerNorm(self.emb_dim)
        self.ym_feat_net = nn.Sequential(
            nn.Linear(self.emb_dim + self.group_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ym_head = nn.Linear(96, self.output_size)

        # Sample-adaptive reliability gate between SNN and YAMNet branches (bounded inside [min_snn_weight, max_snn_weight])
        self.gate_net = nn.Sequential(
            nn.Linear(48 + 96 + self.group_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Joint spiking + semantic interaction residual
        self.joint_head = nn.Sequential(
            nn.Linear(48 + 96, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, self.output_size),
        )

        # Temperature buffers fitted strictly on the validation set
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("snn_rate_scale", torch.tensor(4.5, dtype=torch.float32))
        if self.enable_presence_head:
            self.presence_head = nn.Sequential(
                nn.Linear(48 + 96 + self.output_size + self.group_dim, 48),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(48, 2),  # [alarm_present, siren_present]
            )
            self.register_buffer("presence_temperature", torch.tensor([1.0, 1.0], dtype=torch.float32))
        else:
            self.presence_head = None

    def forward(
        self,
        snn_logits: torch.Tensor,
        snn_lif1_rate: torch.Tensor,
        yamnet_emb: torch.Tensor,
        yamnet_group: torch.Tensor,
    ) -> HybridForwardResult:
        s_feat = self.snn_feat_net(snn_lif1_rate)
        snn_branch_logits = snn_logits + 0.5 * self.snn_res_head(s_feat)

        ym_in = torch.cat([self.emb_norm(yamnet_emb), yamnet_group], dim=1)
        y_feat = self.ym_feat_net(ym_in)
        ym_branch_logits = self.ym_head(y_feat)

        gate_in = torch.cat([s_feat, y_feat, yamnet_group], dim=1)
        gate_raw = torch.sigmoid(self.gate_net(gate_in)).squeeze(1)
        alpha_snn = self.min_snn_weight + (self.max_snn_weight - self.min_snn_weight) * gate_raw

        joint_logits = self.joint_head(torch.cat([s_feat, y_feat], dim=1))
        fused_logits = (
            alpha_snn.unsqueeze(1) * snn_branch_logits
            + (1.0 - alpha_snn.unsqueeze(1)) * ym_branch_logits
            + 0.30 * joint_logits
        )
        cal_probs = F.softmax(fused_logits / self.temperature.clamp(min=0.25, max=10.0), dim=1)
        pres_logits = None
        pres_probs = None
        if self.presence_head is not None:
            p_in = torch.cat([s_feat, y_feat, snn_branch_logits, yamnet_group], dim=1)
            pres_logits = self.presence_head(p_in)
            pres_probs = torch.sigmoid(pres_logits / self.presence_temperature.clamp(min=0.25, max=10.0))
        return HybridForwardResult(
            fused_logits=fused_logits,
            calibrated_probs=cal_probs,
            snn_logits=snn_branch_logits,
            ym_logits=ym_branch_logits,
            alpha_snn=alpha_snn,
            presence_logits=pres_logits,
            presence_probs=pres_probs,
        )


class HybridSnnYamnetClassifier(nn.Module):
    """End-to-end hybrid classifier pairing `SpikingSpectroTemporalSNN` with `SpikingSemanticFusion`."""

    def __init__(
        self,
        snn: SpikingSpectroTemporalSNN,
        fusion: SpikingSemanticFusion,
    ):
        super().__init__()
        self.snn = snn
        self.fusion = fusion

    def forward_from_inputs(
        self,
        snn_tensor: torch.Tensor,
        yamnet_emb: torch.Tensor,
        yamnet_group: torch.Tensor,
    ) -> HybridForwardResult:
        spk_out, mem_out, lif1_rate = self.snn.forward_with_features(snn_tensor)
        rates = spk_out.mean(dim=0)
        snn_logits = (rates + 0.02 * torch.tanh(mem_out[-1])) * self.fusion.snn_rate_scale
        res = self.fusion(snn_logits, lif1_rate, yamnet_emb, yamnet_group)
        res.snn_spk_out = spk_out
        res.snn_mem_out = mem_out
        return res

"""Pure PyTorch loader and exact feature front-end for Google's official pretrained YAMNet (`yamnet.h5`)."""

from dataclasses import dataclass
import csv
import math
import pathlib
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from acoustic_snn.utils.config import PROJECT_ROOT


DEFAULT_YAMNET_DIR = PROJECT_ROOT / "models" / "pretrained" / "yamnet"
DEFAULT_YAMNET_H5 = DEFAULT_YAMNET_DIR / "yamnet.h5"
DEFAULT_YAMNET_CLASS_MAP = DEFAULT_YAMNET_DIR / "yamnet_class_map.csv"

# Official AudioSet index groups from yamnet_class_map.csv (521 classes)
YAMNET_ALARM_INDICES = (304, 313, 382, 384, 389, 392, 393, 394, 475)
# Car alarm (304), Reversing beeps (313), Alarm (382), Telephone bell ringing (384),
# Alarm clock (389), Buzzer (392), Smoke detector (393), Fire alarm (394), Beep/bleep (475)

YAMNET_SIREN_INDICES = (316, 317, 318, 319, 390, 391)
# Emergency vehicle (316), Police car (317), Ambulance (318), Fire engine (319),
# Siren (390), Civil defense siren (391)

YAMNET_BACKGROUND_INDICES = (
    0, 1, 5, 65, 132, 133, 262, 279, 294, 300, 302, 312, 321,
    337, 396, 406, 448, 494, 507, 508, 514, 515,
)
# Speech, Music, Wind, Vehicle/Traffic, Horns, Engine, Whistle, Fan, Pump, Silence, Noise

YAMNET_MACHINERY_INDICES = (337, 338, 342, 343, 344, 345, 406, 448)


def _tf_same_pad(x: torch.Tensor, kernel_size: int = 3, stride: int = 1) -> torch.Tensor:
    """Replicate TensorFlow `padding='same'` asymmetric padding for 2D Conv/DepthwiseConv."""
    if stride == 1:
        pad = kernel_size // 2
        return F.pad(x, (pad, pad, pad, pad))
    _, _, h, w = x.shape
    pad_h = max((math.ceil(h / stride) - 1) * stride + kernel_size - h, 0)
    pad_w = max((math.ceil(w / stride) - 1) * stride + kernel_size - w, 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))


def _tf_linear_to_mel_matrix(
    num_mel_bins: int = 64,
    num_spectrogram_bins: int = 257,
    sample_rate: float = 16000.0,
    lower_edge_hertz: float = 125.0,
    upper_edge_hertz: float = 7500.0,
) -> np.ndarray:
    """Match `tf.signal.linear_to_mel_weight_matrix` exact HTK/Slaney formula."""
    nyquist_hertz = sample_rate / 2.0
    linear_frequencies = np.linspace(0.0, nyquist_hertz, num_spectrogram_bins, dtype=np.float64)[1:]
    spectrogram_bins_mel = 1127.0 * np.log(1.0 + linear_frequencies / 700.0)

    low_mel = 1127.0 * np.log(1.0 + lower_edge_hertz / 700.0)
    high_mel = 1127.0 * np.log(1.0 + upper_edge_hertz / 700.0)
    band_edges_mel = np.linspace(low_mel, high_mel, num_mel_bins + 2, dtype=np.float64)

    lower_edge_mel = band_edges_mel[:-2][None, :]
    center_mel = band_edges_mel[1:-1][None, :]
    upper_edge_mel = band_edges_mel[2:][None, :]

    freq_col = spectrogram_bins_mel[:, None]
    lower_slopes = (freq_col - lower_edge_mel) / np.maximum(center_mel - lower_edge_mel, 1e-12)
    upper_slopes = (upper_edge_mel - freq_col) / np.maximum(upper_edge_mel - center_mel, 1e-12)
    mel_weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    out = np.zeros((num_spectrogram_bins, num_mel_bins), dtype=np.float32)
    out[1:, :] = mel_weights.astype(np.float32)
    return out


class _TFBatchNorm2d(nn.Module):
    """TF BatchNormalization(center=True, scale=False, epsilon=1e-4) fixed-inference module."""

    def __init__(self, num_features: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.register_buffer("beta", torch.zeros(num_features))
        self.register_buffer("moving_mean", torch.zeros(num_features))
        self.register_buffer("moving_variance", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_std = torch.rsqrt(self.moving_variance + self.eps)
        scale = inv_std.view(1, -1, 1, 1)
        shift = (self.beta - self.moving_mean * inv_std).view(1, -1, 1, 1)
        return x * scale + shift


class _ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=0, bias=False)
        self.bn = _TFBatchNorm2d(out_c, eps=1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _tf_same_pad(x, kernel_size=3, stride=self.stride)
        return F.relu(self.bn(self.conv(x)), inplace=True)


class _SeparableConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int):
        super().__init__()
        self.stride = stride
        self.depthwise = nn.Conv2d(in_c, in_c, kernel_size=3, stride=stride, padding=0, groups=in_c, bias=False)
        self.dw_bn = _TFBatchNorm2d(in_c, eps=1e-4)
        self.pointwise = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = _TFBatchNorm2d(out_c, eps=1e-4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _tf_same_pad(x, kernel_size=3, stride=self.stride)
        x = F.relu(self.dw_bn(self.depthwise(x)), inplace=True)
        return F.relu(self.pw_bn(self.pointwise(x)), inplace=True)


_LAYER_SPECS = [
    ("conv", 2, 32),
    ("sep", 1, 64),
    ("sep", 2, 128),
    ("sep", 1, 128),
    ("sep", 2, 256),
    ("sep", 1, 256),
    ("sep", 2, 512),
    ("sep", 1, 512),
    ("sep", 1, 512),
    ("sep", 1, 512),
    ("sep", 1, 512),
    ("sep", 1, 512),
    ("sep", 2, 1024),
    ("sep", 1, 1024),
]


def load_yamnet_class_names(csv_path: pathlib.Path = DEFAULT_YAMNET_CLASS_MAP) -> list[str]:
    names: list[str] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) >= 3:
                names.append(row[2])
    return names


@dataclass
class YamnetOutputs:
    patch_scores: np.ndarray       # (P, 521) sigmoid probabilities
    patch_embeddings: np.ndarray   # (P, 1024)
    mean_scores: np.ndarray        # (521,)
    max_scores: np.ndarray         # (521,)
    mean_embedding: np.ndarray     # (1024,)
    max_embedding: np.ndarray      # (1024,)
    top_class_name: str
    top_class_score: float


class YAMNetTorch(nn.Module):
    """Exact PyTorch implementation of Google YAMNet loaded directly from `yamnet.h5`."""

    def __init__(
        self,
        weights_h5: pathlib.Path = DEFAULT_YAMNET_H5,
        class_map_csv: pathlib.Path = DEFAULT_YAMNET_CLASS_MAP,
        patch_hop_seconds: float = 0.96,
    ):
        super().__init__()
        self.patch_hop_seconds = float(patch_hop_seconds)
        self.class_names = load_yamnet_class_names(class_map_csv) if class_map_csv.is_file() else []

        layers_list: list[nn.Module] = []
        in_c = 1
        for kind, stride, out_c in _LAYER_SPECS:
            if kind == "conv":
                layers_list.append(_ConvBlock(in_c, out_c, stride))
            else:
                layers_list.append(_SeparableConvBlock(in_c, out_c, stride))
            in_c = out_c
        self.layers = nn.ModuleList(layers_list)
        self.classifier = nn.Linear(1024, 521, bias=True)

        self.register_buffer("stft_window", torch.hann_window(400, periodic=True))
        mel_mat = _tf_linear_to_mel_matrix(64, 257, 16000.0, 125.0, 7500.0)
        self.register_buffer("mel_matrix", torch.from_numpy(mel_mat))

        self._load_h5_weights(pathlib.Path(weights_h5))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # Keep Conv2d weights in channels_last format for fast CPU depthwise execution.
        for layer in self.layers:
            layer.to(memory_format=torch.channels_last)

    @torch.no_grad()
    def _load_h5_weights(self, weights_h5: pathlib.Path) -> None:
        if not weights_h5.is_file():
            raise FileNotFoundError(f"Official YAMNet weights not found at {weights_h5}")

        def _load_bn(bn_mod: _TFBatchNorm2d, grp: h5py.Group, prefix: str) -> None:
            bn_mod.beta.copy_(torch.from_numpy(np.asarray(grp[f"{prefix}/beta:0"], dtype=np.float32)))
            bn_mod.moving_mean.copy_(torch.from_numpy(np.asarray(grp[f"{prefix}/moving_mean:0"], dtype=np.float32)))
            bn_mod.moving_variance.copy_(torch.from_numpy(np.asarray(grp[f"{prefix}/moving_variance:0"], dtype=np.float32)))

        with h5py.File(str(weights_h5), "r") as f:
            for idx, (kind, _, _) in enumerate(_LAYER_SPECS):
                lname = f"layer{idx + 1}"
                mod = self.layers[idx]
                if kind == "conv":
                    assert isinstance(mod, _ConvBlock)
                    k = np.asarray(f[f"{lname}/conv/{lname}/conv/kernel:0"], dtype=np.float32)  # (3,3,1,32)
                    mod.conv.weight.copy_(torch.from_numpy(np.transpose(k, (3, 2, 0, 1)).copy()))
                    _load_bn(mod.bn, f[f"{lname}/conv/bn"], f"{lname}/conv/bn")
                else:
                    assert isinstance(mod, _SeparableConvBlock)
                    dw = np.asarray(f[f"{lname}/depthwise_conv/{lname}/depthwise_conv/depthwise_kernel:0"], dtype=np.float32)  # (3,3,C,1)
                    mod.depthwise.weight.copy_(torch.from_numpy(np.transpose(dw, (2, 3, 0, 1)).copy()))
                    _load_bn(mod.dw_bn, f[f"{lname}/depthwise_conv/bn"], f"{lname}/depthwise_conv/bn")
                    pw = np.asarray(f[f"{lname}/pointwise_conv/{lname}/pointwise_conv/kernel:0"], dtype=np.float32)  # (1,1,in,out)
                    mod.pointwise.weight.copy_(torch.from_numpy(np.transpose(pw, (3, 2, 0, 1)).copy()))
                    _load_bn(mod.pw_bn, f[f"{lname}/pointwise_conv/bn"], f"{lname}/pointwise_conv/bn")

            fc_k = np.asarray(f["logits/logits/kernel:0"], dtype=np.float32)  # (1024, 521)
            fc_b = np.asarray(f["logits/logits/bias:0"], dtype=np.float32)    # (521,)
            self.classifier.weight.copy_(torch.from_numpy(fc_k.T.copy()))
            self.classifier.bias.copy_(torch.from_numpy(fc_b.copy()))

    def waveform_to_patches(self, waveform_16k: np.ndarray) -> torch.Tensor:
        """Convert 1D float32 `16 kHz` waveform to `(P, 1, 96, 64)` log-mel patches matching YAMNet."""
        wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
        min_samples = int(round((0.96 + 0.025 - 0.010) * 16000.0))  # 15600 samples -> 96 frames
        n = wav.shape[0]
        if n < min_samples:
            wav = np.pad(wav, (0, min_samples - n))

        w_t = torch.from_numpy(wav)
        stft = torch.stft(
            w_t,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.stft_window,
            center=False,
            return_complex=True,
        )  # (257, F)
        mag = torch.abs(stft).T  # (F, 257)
        mel = torch.matmul(mag, self.mel_matrix)  # (F, 64)
        log_mel = torch.log(mel + 0.001)

        total_frames = int(log_mel.shape[0])
        patch_hop_frames = max(1, int(round(self.patch_hop_seconds / 0.010)))
        patches = log_mel.unfold(dimension=0, size=96, step=patch_hop_frames)  # (P, 64, 96)
        covered_end = (patches.shape[0] - 1) * patch_hop_frames + 96 if patches.shape[0] > 0 else 0
        # Include an end-aligned final patch if >= 80 ms of audio remains uncovered, avoiding silence padding.
        if total_frames >= 96 and (total_frames - covered_end) >= 8:
            tail_patch = log_mel[-96:].T.unsqueeze(0)  # (1, 64, 96)
            patches = torch.cat([patches, tail_patch], dim=0)
        patches = patches.transpose(1, 2).unsqueeze(1).contiguous()  # (P, 1, 96, 64)
        return patches

    @torch.no_grad()
    def forward_patches(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = patches.to(memory_format=torch.channels_last)
        for layer in self.layers:
            x = layer(x)
        # TF GlobalAveragePooling2D over (H=3, W=2)
        emb = x.mean(dim=(2, 3))  # (P, 1024)
        scores = torch.sigmoid(self.classifier(emb))  # (P, 521)
        return scores, emb

    @torch.no_grad()
    def predict_batch(
        self, waveforms_16k: np.ndarray | list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batch-evaluate waveforms of equal/arbitrary length into `(mean_scores, max_scores, mean_emb, max_emb)`."""
        patch_list: list[torch.Tensor] = []
        counts: list[int] = []
        for wav in waveforms_16k:
            p = self.waveform_to_patches(wav)
            patch_list.append(p)
            counts.append(int(p.shape[0]))
        all_patches = torch.cat(patch_list, dim=0)
        scores_t, emb_t = self.forward_patches(all_patches)
        scores_np = scores_t.cpu().numpy().astype(np.float32)
        emb_np = emb_t.cpu().numpy().astype(np.float32)

        n = len(counts)
        mean_scores = np.zeros((n, 521), dtype=np.float32)
        max_scores = np.zeros((n, 521), dtype=np.float32)
        mean_emb = np.zeros((n, 1024), dtype=np.float32)
        max_emb = np.zeros((n, 1024), dtype=np.float32)
        offset = 0
        for i, c in enumerate(counts):
            s_slice = scores_np[offset:offset + c]
            e_slice = emb_np[offset:offset + c]
            mean_scores[i] = s_slice.mean(axis=0)
            max_scores[i] = s_slice.max(axis=0)
            mean_emb[i] = e_slice.mean(axis=0)
            max_emb[i] = e_slice.max(axis=0)
            offset += c
        return mean_scores, max_scores, mean_emb, max_emb

    @torch.no_grad()
    def predict_waveform(self, waveform_16k: np.ndarray) -> YamnetOutputs:
        patches = self.waveform_to_patches(waveform_16k)
        scores_t, emb_t = self.forward_patches(patches)
        scores = scores_t.cpu().numpy().astype(np.float32)
        emb = emb_t.cpu().numpy().astype(np.float32)
        mean_scores = scores.mean(axis=0)
        max_scores = scores.max(axis=0)
        top_idx = int(np.argmax(mean_scores))
        top_name = self.class_names[top_idx] if top_idx < len(self.class_names) else f"class_{top_idx}"
        return YamnetOutputs(
            patch_scores=scores,
            patch_embeddings=emb,
            mean_scores=mean_scores,
            max_scores=max_scores,
            mean_embedding=emb.mean(axis=0),
            max_embedding=emb.max(axis=0),
            top_class_name=top_name,
            top_class_score=float(mean_scores[top_idx]),
        )


def extract_yamnet_group_features(
    mean_scores: np.ndarray,
    max_scores: np.ndarray,
) -> np.ndarray:
    """
    Build a compact 9-dim semantically grounded AudioSet group summary vector:
      [mean_alarm_max, max_alarm_max, noisyor_alarm,
       mean_siren_max, max_siren_max, noisyor_siren,
       mean_bg_max, max_bg_max, mach_max]
    """
    def _group_stats(idxs: tuple[int, ...]) -> tuple[float, float, float]:
        ms = mean_scores[list(idxs)]
        xs = max_scores[list(idxs)]
        p_mean_pool = float(np.max(ms))
        p_max_pool = float(np.max(xs))
        p_noisyor = float(1.0 - np.prod(1.0 - np.clip(ms, 0.0, 0.9999)))
        return p_mean_pool, p_max_pool, p_noisyor

    a1, a2, a3 = _group_stats(YAMNET_ALARM_INDICES)
    s1, s2, s3 = _group_stats(YAMNET_SIREN_INDICES)
    b1, b2, _ = _group_stats(YAMNET_BACKGROUND_INDICES)
    m_max = float(np.max(mean_scores[list(YAMNET_MACHINERY_INDICES)]))
    return np.asarray([a1, a2, a3, s1, s2, s3, b1, b2, m_max], dtype=np.float32)

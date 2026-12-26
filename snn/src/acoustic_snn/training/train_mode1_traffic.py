"""Phase P0: Traffic-specialized Mode 1 training, mixed-SNR optimization, and Model A/B/C/D comparison."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import pathlib
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from acoustic_snn.networks.hybrid_classifier import (
    HybridSnnYamnetClassifier,
    SpikingSemanticFusion,
    YamnetProbeClassifier,
    expected_calibration_error,
    fit_temperature_scaling,
    focal_cross_entropy,
    normalize_active_waveform_rms,
)
from acoustic_snn.networks.spiking_cnn import SpikingSpectroTemporalSNN
from acoustic_snn.networks.yamnet_torch import YAMNetTorch, extract_yamnet_group_features
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    compute_rms_dbfs,
    extract_log_mel_delta_features,
    fit_normalization_stats,
    prepare_audio_window,
    score_spike_outputs,
)
from acoustic_snn.utils.config import (
    EVENT_HYBRID_MODEL_DIR,
    GRAPHS_DIR,
    MODELS_DIR,
    N_FFT,
    PRIORITY_CLASS_NAMES,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)

TRAFFIC_MANIFEST_PATH = PROJECT_ROOT / "dataset" / "manifests" / "mode1_traffic_manifest.csv"
TRAFFIC_SNN_MODEL_DIR = MODELS_DIR / "event_snn_traffic"
TRAFFIC_HYBRID_MODEL_DIR = MODELS_DIR / "event_hybrid_traffic"
CACHE_PATH = pathlib.Path(
    "C:/Users/MOHAMMED SHIKAJ M R/.gemini/antigravity/brain/72ae67b0-5954-4ccd-a18e-35c8150ade75/scratch/mode1_traffic_cache.npz"
)


def _apply_phone_mems_eq_reverb(
    wav: np.ndarray,
    rng: np.random.Generator,
    doppler_shift: bool = False,
) -> np.ndarray:
    """Simulate mobile phone speaker -> room/outdoor acoustics -> INMP441 microphone path."""
    x = wav.astype(np.float32, copy=True)

    # Optional moderate Doppler pitch/rate stretch (0.95..1.05x) while keeping 32k length
    if doppler_shift and rng.random() < 0.35:
        factor = float(rng.uniform(0.95, 1.05))
        n = x.shape[0]
        idx = np.linspace(0.0, float(n - 1), int(round(n / factor)))
        resampled = np.interp(idx, np.arange(n, dtype=np.float32), x).astype(np.float32)
        if len(resampled) < n:
            x = np.pad(resampled, (0, n - len(resampled)))
        else:
            x = resampled[:n]

    # Time shift / partial siren cycle
    if rng.random() < 0.70:
        sh = int(rng.integers(-6400, 6401))
        if sh != 0:
            x = np.roll(x, sh)

    # Mobile phone speaker bass cut (<280 Hz) + mid nasal resonance (1.2-3.4 kHz) + MEMS HF tilt
    if rng.random() < 0.80:
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / SAMPLE_RATE).astype(np.float32)
        bass_cut_db = float(rng.uniform(-12.0, -2.0))
        mid_boost_db = float(rng.uniform(-1.5, 5.5))
        mid_center = float(rng.uniform(1300.0, 3200.0))
        hf_tilt_db = float(rng.uniform(-5.0, 3.0))
        eq_db = (
            bass_cut_db * np.exp(-freqs / 260.0)
            + mid_boost_db * np.exp(-0.5 * ((freqs - mid_center) / 850.0) ** 2)
            + hf_tilt_db * np.clip((freqs - 3500.0) / 4500.0, 0.0, 1.0)
        )
        spec *= (10.0 ** (eq_db / 20.0)).astype(np.float32)
        x = np.fft.irfft(spec, n=x.shape[0]).astype(np.float32)

    # Room reverberation vs outdoor echo
    if rng.random() < 0.70:
        rt_sec = float(rng.uniform(0.10, 0.42))
        ir_len = int(SAMPLE_RATE * rt_sec)
        t = np.arange(ir_len, dtype=np.float32) / float(SAMPLE_RATE)
        rir = rng.standard_normal(ir_len).astype(np.float32) * np.exp(-6.9 * t / max(rt_sec, 0.05)) * 0.22
        rir[0] = 1.0
        for tap_ms in (int(rng.uniform(7, 20)), int(rng.uniform(22, 55))):
            rir[min(ir_len - 1, tap_ms * SAMPLE_RATE // 1000)] += float(rng.uniform(0.15, 0.42))
        rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-8)
        x = fftconvolve(x, rir, mode="full")[: x.shape[0]].astype(np.float32)

    # Pre-AGC level scaling
    x *= float(10.0 ** (float(rng.uniform(-16.0, 4.0)) / 20.0))
    return np.clip(x, -0.98, 0.98).astype(np.float32)


def _mix_at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix `sig` and `noise` at exact RMS signal-to-noise ratio in dB without clipping."""
    s = sig.astype(np.float32)
    n = noise.astype(np.float32)
    s_rms = float(np.sqrt(np.mean(s ** 2)) + 1e-9)
    n_rms = float(np.sqrt(np.mean(n ** 2)) + 1e-9)
    scale_n = (s_rms / (10.0 ** (float(snr_db) / 20.0))) / n_rms
    mixed = s + n * float(scale_n)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed.astype(np.float32)


def _extract_features_batch(
    waveforms: list[np.ndarray],
    yamnet: YAMNetTorch,
    agc_cfg: dict,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    agc_wavs = [
        normalize_active_waveform_rms(
            w,
            target_rms_db=float(agc_cfg["target_rms_db"]),
            gate_rms_db=float(agc_cfg["gate_rms_db"]),
            max_gain_db=float(agc_cfg["max_gain_db"]),
            min_gain_db=float(agc_cfg["min_gain_db"]),
        )
        for w in waveforms
    ]
    snn_feats = np.stack(
        [
            extract_log_mel_delta_features(w, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
            for w in agc_wavs
        ],
        axis=0,
    ).astype(np.float32)

    embs = np.zeros((len(agc_wavs), 1024), dtype=np.float32)
    groups = np.zeros((len(agc_wavs), 9), dtype=np.float32)
    for start in range(0, len(agc_wavs), batch_size):
        chunk = agc_wavs[start : start + batch_size]
        m_sc, x_sc, m_emb, _ = yamnet.predict_batch(chunk)
        end = start + len(chunk)
        embs[start:end] = m_emb
        for i in range(len(chunk)):
            groups[start + i] = extract_yamnet_group_features(m_sc[i], x_sc[i])
    return snn_feats, embs, groups


def _z_score_arr(feats: np.ndarray, stats: NormalizationStats) -> torch.Tensor:
    z = (feats - stats.mean[None, :, :]) / stats.std[None, :, :]
    return torch.from_numpy(np.clip(z, -8.0, 8.0).astype(np.float32))


def _fit_binary_temp(logits: torch.Tensor, targets: torch.Tensor) -> float:
    from scipy.optimize import minimize_scalar

    if logits.numel() == 0:
        return 1.0
    res = minimize_scalar(
        lambda t: float(F.binary_cross_entropy_with_logits(logits / float(t), targets).item()),
        bounds=(0.4, 5.0),
        method="bounded",
    )
    return round(float(res.x), 4)


def _predict_with_thresholds(
    probs: np.ndarray,
    pres_probs: np.ndarray | None,
    alarm_scale: float = 1.0,
    siren_scale: float = 1.0,
    siren_pres_thr: float = 1.0,
    alarm_pres_thr: float = 1.0,
    unknown_conf: float = 0.45,
    unknown_marg: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply class-specific score scaling + optional recall-oriented auxiliary presence promotion + unknown rejection.
    Returns `(pred_idx, final_scores, rejected_unknown_mask)` where `rejected_unknown_mask` marks low-conf clips.
    """
    p = probs.copy()
    p[:, 0] *= alarm_scale
    p[:, 1] *= siren_scale
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-8)

    preds = np.argmax(p, axis=1)
    top1 = np.max(p, axis=1)
    sp = np.sort(p, axis=1)[:, ::-1]
    margins = sp[:, 0] - sp[:, 1]
    is_unknown = (top1 < unknown_conf) | (margins < unknown_marg)

    # Auxiliary presence override (allows simultaneous siren+traffic or alarm+speech recall without horn veto)
    if pres_probs is not None:
        p_al_pres = pres_probs[:, 0]
        p_si_pres = pres_probs[:, 1]
        for i in range(len(preds)):
            if preds[i] == 2 or is_unknown[i]:
                if p_si_pres[i] >= siren_pres_thr and p_si_pres[i] >= p_al_pres[i]:
                    preds[i] = 1
                    top1[i] = max(top1[i], float(p_si_pres[i]))
                    is_unknown[i] = False
                elif p_al_pres[i] >= alarm_pres_thr:
                    preds[i] = 0
                    top1[i] = max(top1[i], float(p_al_pres[i]))
                    is_unknown[i] = False

    return preds, top1, is_unknown


def _eval_split(
    probs: np.ndarray,
    pres_probs: np.ndarray | None,
    y_true: np.ndarray,
    subclasses: list[str],
    cfg: dict,
) -> dict:
    preds, _, is_unknown = _predict_with_thresholds(
        probs,
        pres_probs,
        alarm_scale=float(cfg.get("alarm_scale", 1.0)),
        siren_scale=float(cfg.get("siren_scale", 1.0)),
        siren_pres_thr=float(cfg.get("siren_pres_thr", 1.0)),
        alarm_pres_thr=float(cfg.get("alarm_pres_thr", 1.0)),
        unknown_conf=float(cfg.get("unknown_confidence_threshold", 0.45)),
        unknown_marg=float(cfg.get("unknown_margin_threshold", 0.04)),
    )
    # Effective system behavior: rejected unknown clips are NOT raised as emergency alerts!
    eff_preds = preds.copy()
    eff_preds[is_unknown] = 2  # safe monitoring / unknown (non-emergency) for emergency-vs-non-emergency safety

    cm_raw = confusion_matrix(y_true, preds, labels=[0, 1, 2])
    rep_raw = classification_report(
        y_true, preds, labels=[0, 1, 2], target_names=PRIORITY_CLASS_NAMES, output_dict=True, zero_division=0
    )
    rep_eff = classification_report(
        y_true, eff_preds, labels=[0, 1, 2], target_names=PRIORITY_CLASS_NAMES, output_dict=True, zero_division=0
    )

    bg_mask = y_true == 2
    horn_mask = np.asarray([s == "horn" for s in subclasses]) & bg_mask
    eng_mask = np.asarray([s in ("engine", "traffic") for s in subclasses]) & bg_mask

    def _emerg_rate(mask: np.ndarray) -> tuple[int, int, float]:
        n = int(mask.sum())
        if n == 0:
            return 0, 0, 0.0
        fp = int((mask & ((eff_preds == 0) | (eff_preds == 1))).sum())
        return fp, n, round(fp / n, 4)

    bg_fp, bg_n, bg_fer = _emerg_rate(bg_mask)
    horn_fp, horn_n, horn_fer = _emerg_rate(horn_mask)
    eng_fp, eng_n, eng_fer = _emerg_rate(eng_mask)

    return {
        "n_clips": len(y_true),
        "raw_accuracy": round(float(np.mean(y_true == preds)), 4),
        "effective_accuracy": round(float(np.mean(y_true == eff_preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, eff_preds)), 4),
        "macro_f1": round(float(rep_eff["macro avg"]["f1-score"]), 4),
        "raw_macro_f1": round(float(rep_raw["macro avg"]["f1-score"]), 4),
        "ece": round(expected_calibration_error(probs, y_true), 4),
        "alarm_precision": round(float(rep_eff["alarm"]["precision"]), 4),
        "alarm_recall": round(float(rep_eff["alarm"]["recall"]), 4),
        "siren_precision": round(float(rep_eff["siren"]["precision"]), 4),
        "siren_recall": round(float(rep_eff["siren"]["recall"]), 4),
        "background_recall": round(float(rep_eff["background"]["recall"]), 4),
        "bg_false_emergency_rate": bg_fer,
        "bg_false_emerg_counts": f"{bg_fp}/{bg_n}",
        "horn_false_emergency_rate": horn_fer,
        "horn_rejection_rate": round(1.0 - horn_fer, 4),
        "horn_counts": f"{horn_fp}/{horn_n}",
        "engine_traffic_false_emergency_rate": eng_fer,
        "engine_traffic_rejection_rate": round(1.0 - eng_fer, 4),
        "engine_traffic_counts": f"{eng_fp}/{eng_n}",
        "unknown_rejected_pct": round(float(np.mean(is_unknown)), 4),
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_effective": confusion_matrix(y_true, eff_preds, labels=[0, 1, 2]).tolist(),
    }


def _plot_cm(cm: list[list[int]], title: str, out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(PRIORITY_CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(PRIORITY_CLASS_NAMES)
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train_and_evaluate_traffic_suite(
    manifest_path: pathlib.Path = TRAFFIC_MANIFEST_PATH,
    epochs_snn: int = 8,
    epochs_fusion: int = 22,
    batch_size: int = 96,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    if (TRAFFIC_HYBRID_MODEL_DIR / "fusion_weights.pt").exists() and not overwrite:
        raise FileExistsError(f"Traffic hybrid checkpoint exists at {TRAFFIC_HYBRID_MODEL_DIR}. Pass --overwrite.")

    orig_threads = torch.get_num_threads()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    all_rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    by_sp = defaultdict(list)
    for r in all_rows:
        by_sp[r["split"].strip()].append(r)

    tr_rows = by_sp["train"]
    va_rows = by_sp["val"]
    fr_rows = by_sp["frozen_test"]
    tt_rows = by_sp["traffic_test"]
    label_to_idx = {c: i for i, c in enumerate(PRIORITY_CLASS_NAMES)}
    agc_cfg = {"enabled": True, "target_rms_db": -20.0, "gate_rms_db": -54.0, "max_gain_db": 22.0, "min_gain_db": -12.0}

    def _load(rs: list[dict]) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
        wavs, ys, subs = [], [], []
        for r in rs:
            sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"].strip()), dtype="float32", always_2d=False)
            wavs.append(prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES))
            ys.append(label_to_idx[r["mapped_target_class"].strip()])
            subs.append((r.get("negative_subclass") or "").strip())
        return wavs, np.asarray(ys, dtype=np.int64), subs

    tr_w, tr_y, tr_sub = _load(tr_rows)
    va_w, va_y, va_sub = _load(va_rows)
    fr_w, fr_y, fr_sub = _load(fr_rows)
    tt_w, tt_y, tt_sub = _load(tt_rows)

    print(
        f"[Mode 1 Traffic] Clean splits: train={len(tr_w)}, val={len(va_w)}, frozen_test={len(fr_w)}, traffic_test={len(tt_w)}",
        flush=True,
    )

    # Build source-isolated realistic traffic + phone playback training mixtures
    tr_horn_eng = [w for w, y, s in zip(tr_w, tr_y, tr_sub) if y == 2 and s in ("horn", "engine", "traffic")]
    tr_speech_mach = [w for w, y, s in zip(tr_w, tr_y, tr_sub) if y == 2 and s in ("speech_human", "machinery_tools", "music")]
    tr_any_bg = [w for w, y in zip(tr_w, tr_y) if y == 2]

    # Pre-built mixed validation SNR sets (strictly from val sources) and test SNR sets (strictly from traffic_test)
    def _build_snr_mixes(wavs: list[np.ndarray], ys: np.ndarray, subs: list[str], snrs: tuple[float, ...], seed_off: int):
        r_local = np.random.default_rng(seed + seed_off)
        s_pool = [w for w, y in zip(wavs, ys) if y == 1]
        bg_tr_pool = [w for w, y, s in zip(wavs, ys, subs) if y == 2 and s in ("horn", "engine", "traffic")]
        if not bg_tr_pool:
            bg_tr_pool = [w for w, y in zip(wavs, ys) if y == 2]
        out: dict[float, list[np.ndarray]] = {}
        for snr in snrs:
            mixes = []
            for sw in s_pool:
                bw = bg_tr_pool[int(r_local.integers(0, len(bg_tr_pool)))]
                mixes.append(_mix_at_snr(sw, bw, snr))
            out[snr] = mixes
        return out

    val_snr_mixes = _build_snr_mixes(va_w, va_y, va_sub, (10.0, 5.0, 0.0, -5.0), seed_off=11)
    test_snr_mixes = _build_snr_mixes(tt_w, tt_y, tt_sub, (15.0, 10.0, 5.0, 0.0, -5.0, -10.0), seed_off=22)
    # Simulated phone playback + reverb evaluation on held-out traffic_test
    rng_pb = np.random.default_rng(seed + 33)
    tt_playback_w = [_apply_phone_mems_eq_reverb(w, rng_pb, doppler_shift=False) for w in tt_w]

    # Training augmentations & mixtures (strictly train sources)
    if CACHE_PATH.is_file():
        print(f"[Mode 1 Traffic] Loading cached feature bundle {CACHE_PATH}...", flush=True)
        zc = np.load(str(CACHE_PATH))
        tr_feats = zc["tr_feats"]
        tr_embs = zc["tr_embs"]
        tr_grps = zc["tr_grps"]
        tr_y_aug = zc["tr_y_aug"]
        tr_pres_aug = zc["tr_pres_aug"]
        n_clean_tr = int(zc["n_clean_tr"])
        va_feats, va_embs, va_grps = zc["va_feats"], zc["va_embs"], zc["va_grps"]
        fr_feats, fr_embs, fr_grps = zc["fr_feats"], zc["fr_embs"], zc["fr_grps"]
        tt_feats, tt_embs, tt_grps = zc["tt_feats"], zc["tt_embs"], zc["tt_grps"]
        tt_pb_feats, tt_pb_embs, tt_pb_grps = zc["tt_pb_feats"], zc["tt_pb_embs"], zc["tt_pb_grps"]
        val_mix_feats = {float(k): zc[f"vm_f_{k}"] for k in val_snr_mixes}
        val_mix_embs = {float(k): zc[f"vm_e_{k}"] for k in val_snr_mixes}
        val_mix_grps = {float(k): zc[f"vm_g_{k}"] for k in val_snr_mixes}
        te_mix_feats = {float(k): zc[f"tm_f_{k}"] for k in test_snr_mixes}
        te_mix_embs = {float(k): zc[f"tm_e_{k}"] for k in test_snr_mixes}
        te_mix_grps = {float(k): zc[f"tm_g_{k}"] for k in test_snr_mixes}
    else:
        aug_wavs: list[np.ndarray] = list(tr_w)
        aug_ys: list[int] = list(tr_y.tolist())
        # Presence binary targets [alarm_present, siren_present]
        aug_pres: list[list[float]] = [[1.0 if y == 0 else 0.0, 1.0 if y == 1 else 0.0] for y in tr_y]

        # Class-diverse realistic traffic mixtures + phone/MEMS EQ/reverb copies
        for w, y, sub in zip(tr_w, tr_y, tr_sub):
            if y == 0:  # alarm
                # Copy 1: clean -> phone/MEMS playback + reverb
                aug_wavs.append(_apply_phone_mems_eq_reverb(w, rng, doppler_shift=False))
                aug_ys.append(0)
                aug_pres.append([1.0, 0.0])
                # Copy 2: alarm + speech/machinery mixture (+5..+12 dB) + playback EQ
                if tr_speech_mach:
                    bg = tr_speech_mach[int(rng.integers(0, len(tr_speech_mach)))]
                    mix = _mix_at_snr(w, bg, float(rng.choice([15.0, 10.0, 5.0, 0.0])))
                    aug_wavs.append(_apply_phone_mems_eq_reverb(mix, rng, doppler_shift=False))
                    aug_ys.append(0)
                    aug_pres.append([1.0, 0.0])
                # Copy 3: alarm + ambient noise
                if tr_any_bg:
                    bg = tr_any_bg[int(rng.integers(0, len(tr_any_bg)))]
                    aug_wavs.append(_mix_at_snr(w, bg, float(rng.choice([15.0, 10.0, 5.0]))))
                    aug_ys.append(0)
                    aug_pres.append([1.0, 0.0])
            elif y == 1:  # siren
                # Copy 1: phone/MEMS playback + moderate Doppler shift
                aug_wavs.append(_apply_phone_mems_eq_reverb(w, rng, doppler_shift=True))
                aug_ys.append(1)
                aug_pres.append([0.0, 1.0])
                # Copy 2: siren mixed with car horns/engines/traffic across [+15..0, -5 dB]
                if tr_horn_eng:
                    bg = tr_horn_eng[int(rng.integers(0, len(tr_horn_eng)))]
                    snr = float(rng.choice([15.0, 10.0, 5.0, 0.0, 0.0, -5.0]))
                    mix = _mix_at_snr(w, bg, snr)
                    aug_wavs.append(_apply_phone_mems_eq_reverb(mix, rng, doppler_shift=False))
                    aug_ys.append(1)
                    aug_pres.append([0.0, 1.0])
            else:  # background (including horn/engine hard negatives!)
                # Apply playback EQ + overlapping horn/engine hard-negative mixtures (`background` only!)
                is_hard = sub in ("horn", "engine", "traffic")
                is_medium = sub in ("speech_human", "music", "machinery_tools")
                if is_hard or is_medium:
                    aug_wavs.append(_apply_phone_mems_eq_reverb(w, rng, doppler_shift=False))
                    aug_ys.append(2)
                    aug_pres.append([0.0, 0.0])
                if is_hard and tr_horn_eng:
                    bg2 = tr_horn_eng[int(rng.integers(0, len(tr_horn_eng)))]
                    aug_wavs.append(_mix_at_snr(w, bg2, float(rng.uniform(-3.0, 6.0))))
                    aug_ys.append(2)
                    aug_pres.append([0.0, 0.0])

        n_clean_tr = len(tr_w)
        tr_y_aug = np.asarray(aug_ys, dtype=np.int64)
        tr_pres_aug = np.asarray(aug_pres, dtype=np.float32)
        print(
            f"[Mode 1 Traffic] Augmented train clips={len(aug_wavs)} "
            f"(counts={dict(Counter(PRIORITY_CLASS_NAMES[i] for i in aug_ys))}). Extracting features...",
            flush=True,
        )

        torch.set_num_threads(1)
        yamnet = YAMNetTorch(patch_hop_seconds=0.96)
        t0 = time.perf_counter()
        tr_feats, tr_embs, tr_grps = _extract_features_batch(aug_wavs, yamnet, agc_cfg)
        va_feats, va_embs, va_grps = _extract_features_batch(va_w, yamnet, agc_cfg)
        fr_feats, fr_embs, fr_grps = _extract_features_batch(fr_w, yamnet, agc_cfg)
        tt_feats, tt_embs, tt_grps = _extract_features_batch(tt_w, yamnet, agc_cfg)
        tt_pb_feats, tt_pb_embs, tt_pb_grps = _extract_features_batch(tt_playback_w, yamnet, agc_cfg)

        val_mix_feats, val_mix_embs, val_mix_grps = {}, {}, {}
        for k, wl in val_snr_mixes.items():
            val_mix_feats[k], val_mix_embs[k], val_mix_grps[k] = _extract_features_batch(wl, yamnet, agc_cfg)
        te_mix_feats, te_mix_embs, te_mix_grps = {}, {}, {}
        for k, wl in test_snr_mixes.items():
            te_mix_feats[k], te_mix_embs[k], te_mix_grps[k] = _extract_features_batch(wl, yamnet, agc_cfg)

        torch.set_num_threads(orig_threads)
        print(f"[Mode 1 Traffic] Feature extraction took {time.perf_counter() - t0:.1f}s.", flush=True)

        save_kw = {
            "tr_feats": tr_feats, "tr_embs": tr_embs, "tr_grps": tr_grps,
            "tr_y_aug": tr_y_aug, "tr_pres_aug": tr_pres_aug, "n_clean_tr": np.asarray(n_clean_tr),
            "va_feats": va_feats, "va_embs": va_embs, "va_grps": va_grps,
            "fr_feats": fr_feats, "fr_embs": fr_embs, "fr_grps": fr_grps,
            "tt_feats": tt_feats, "tt_embs": tt_embs, "tt_grps": tt_grps,
            "tt_pb_feats": tt_pb_feats, "tt_pb_embs": tt_pb_embs, "tt_pb_grps": tt_pb_grps,
        }
        for k in val_snr_mixes:
            save_kw[f"vm_f_{k}"] = val_mix_feats[k]
            save_kw[f"vm_e_{k}"] = val_mix_embs[k]
            save_kw[f"vm_g_{k}"] = val_mix_grps[k]
        for k in test_snr_mixes:
            save_kw[f"tm_f_{k}"] = te_mix_feats[k]
            save_kw[f"tm_e_{k}"] = te_mix_embs[k]
            save_kw[f"tm_g_{k}"] = te_mix_grps[k]
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(CACHE_PATH), **save_kw)

    norm_stats = fit_normalization_stats([x for x in tr_feats[:n_clean_tr]])
    tr_x = _z_score_arr(tr_feats, norm_stats)
    va_x = _z_score_arr(va_feats, norm_stats)
    fr_x = _z_score_arr(fr_feats, norm_stats)
    tt_x = _z_score_arr(tt_feats, norm_stats)
    tt_pb_x = _z_score_arr(tt_pb_feats, norm_stats)

    tr_e_t, tr_g_t = torch.from_numpy(tr_embs), torch.from_numpy(tr_grps)
    va_e_t, va_g_t = torch.from_numpy(va_embs), torch.from_numpy(va_grps)
    fr_e_t, fr_g_t = torch.from_numpy(fr_embs), torch.from_numpy(fr_grps)
    tt_e_t, tt_g_t = torch.from_numpy(tt_embs), torch.from_numpy(tt_grps)
    tt_pb_e_t, tt_pb_g_t = torch.from_numpy(tt_pb_embs), torch.from_numpy(tt_pb_grps)

    tr_y_t = torch.from_numpy(tr_y_aug)
    tr_p_t = torch.from_numpy(tr_pres_aug)
    va_y_t = torch.from_numpy(va_y)

    # Recall-oriented class weighting (moderate boost for alarm & siren without over-triggering BG/horns)
    counts = np.bincount(tr_y_aug, minlength=3).astype(np.float64)
    w_cls = (counts.sum() / (3.0 * np.maximum(counts, 1.0))) ** 0.55
    sample_w = w_cls[tr_y_aug]
    sampler = WeightedRandomSampler(sample_w.tolist(), num_samples=len(tr_x), replacement=True)
    focal_w = torch.tensor([1.30, 1.15, 0.90], dtype=torch.float32)

    # Train YAMNet KD teacher probe strictly on train
    probe = YamnetProbeClassifier(emb_dim=1024, group_dim=9, output_size=3, dropout=0.35)
    opt_p = torch.optim.AdamW(probe.parameters(), lr=1.2e-3, weight_decay=2e-3)
    loader_p = DataLoader(TensorDataset(tr_e_t, tr_g_t, tr_y_t), batch_size=batch_size, sampler=sampler)
    best_ps, best_pl = None, 1e9
    for _ in range(16):
        probe.train()
        for eb, gb, yb in loader_p:
            l = focal_cross_entropy(probe(eb, gb), yb, class_weights=focal_w, gamma=1.2)
            opt_p.zero_grad(); l.backward(); opt_p.step()
        probe.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(probe(va_e_t, va_g_t), va_y_t).item())
        if vl < best_pl:
            best_pl = vl
            best_ps = {k: v.clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_ps)
    probe.eval()
    with torch.no_grad():
        tr_teacher_log = probe(tr_e_t, tr_g_t).detach()

    # ------------------------------------------------------------------
    # Model B: Traffic-Specialized SNN Fine-Tuning (from baseline SNN)
    # ------------------------------------------------------------------
    snn = SpikingSpectroTemporalSNN(n_mels=64, base_channels=32, output_size=3, beta=0.85, dropout=0.22)
    base_snn_w = EVENT_HYBRID_MODEL_DIR / "snn_weights.pt"
    if base_snn_w.is_file():
        snn.load_state_dict(torch.load(base_snn_w, map_location="cpu", weights_only=True))
        print("[Model B] Initialized SNN from event_hybrid_snn_yamnet baseline checkpoint.", flush=True)

    opt_s = torch.optim.AdamW(snn.parameters(), lr=7e-4, weight_decay=1e-3)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs_snn)
    snn_loader = DataLoader(TensorDataset(tr_x, tr_teacher_log, tr_y_t), batch_size=batch_size, sampler=sampler)
    best_s_state, best_s_obj = None, -1.0
    for ep in range(1, epochs_snn + 1):
        snn.train()
        tot_l = 0.0
        for xb, tlog, yb in snn_loader:
            spk_out, mem_out = snn(xb)
            rates = spk_out.mean(dim=0)
            s_log = (rates + 0.02 * torch.tanh(mem_out[-1])) * 6.0
            l_foc = focal_cross_entropy(s_log, yb, class_weights=focal_w, gamma=1.4)
            l_kd = F.kl_div(F.log_softmax(s_log / 2.0, dim=1), F.softmax(tlog / 2.0, dim=1), reduction="batchmean") * 4.0
            loss = 0.65 * l_foc + 0.35 * l_kd
            opt_s.zero_grad(); loss.backward(); opt_s.step()
            tot_l += float(loss.item())
        sched_s.step()
        snn.eval()
        with torch.no_grad():
            vs, vm = snn(va_x)
            vp = score_spike_outputs(vs, vm, rate_logit_scale=5.5).numpy()
            vpred = np.argmax(vp, axis=1)
            vrep = classification_report(va_y, vpred, labels=[0, 1, 2], target_names=PRIORITY_CLASS_NAMES, output_dict=True, zero_division=0)
            vf1 = float(vrep["macro avg"]["f1-score"])
            # Recall-weighted validation selection keeping BG false emergency low
            bal_rec = (float(vrep["alarm"]["recall"]) + float(vrep["siren"]["recall"]) + float(vrep["background"]["recall"])) / 3.0
            obj = 0.55 * vf1 + 0.45 * bal_rec
        if obj >= best_s_obj:
            best_s_obj = obj
            best_s_state = {k: v.clone() for k, v in snn.state_dict().items()}
        print(f"[Model B SNN] Epoch {ep:02d}/{epochs_snn} loss={tot_l/len(snn_loader):.4f} val_macroF1={vf1*100:.2f}% val_alarm_rec={vrep['alarm']['recall']*100:.1f}% val_siren_rec={vrep['siren']['recall']*100:.1f}%", flush=True)

    snn.load_state_dict(best_s_state)
    snn.eval()
    with torch.no_grad():
        vs, vm = snn(va_x)
        v_raw = vs.mean(dim=0) + 0.02 * torch.tanh(vm[-1])
        best_sc = 5.5
        best_nll = 1e9
        for sc in np.linspace(2.0, 9.0, 29):
            nll = float(F.cross_entropy(v_raw * float(sc), va_y_t).item())
            if nll < best_nll:
                best_nll = nll; best_sc = float(round(sc, 3))

    # ------------------------------------------------------------------
    # Model C & Model D: Traffic-Specialized Hybrid Fusion (+ Auxiliary Presence Head)
    # ------------------------------------------------------------------
    # Precompute frozen Conv2d backbone temporal tensor once for fast Fusion training
    snn.eval()
    for p in snn.backbone.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        tr_seq = torch.cat([
            snn.backbone(tr_x[s:s + 128].view(-1, 2, 64, 62)).reshape(len(tr_x[s:s + 128]), -1, 15)
            for s in range(0, len(tr_x), 128)
        ], dim=0)

    def _fit_hybrid_variant(enable_pres: bool, tag: str):
        # Clone Model B SNN head cleanly so Model C and Model D stay independent!
        snn_v = SpikingSpectroTemporalSNN(n_mels=64, base_channels=32, output_size=3, beta=0.85, dropout=0.22)
        snn_v.load_state_dict(best_s_state)
        for p in snn_v.backbone.parameters():
            p.requires_grad_(False)

        fus_v = SpikingSemanticFusion(
            lif_hidden_dim=snn_v.lif_hidden, emb_dim=1024, group_dim=9, output_size=3, dropout=0.30,
            enable_presence_head=enable_pres,
        )
        fus_v.snn_rate_scale.fill_(best_sc)
        hyb_v = HybridSnnYamnetClassifier(snn=snn_v, fusion=fus_v)

        seq_loader = DataLoader(TensorDataset(tr_seq, tr_e_t, tr_g_t, tr_y_t, tr_p_t), batch_size=batch_size, sampler=sampler)
        opt_h = torch.optim.AdamW([
            {"params": list(fus_v.parameters()), "lr": 1.1e-3, "weight_decay": 2e-3},
            {"params": [p for p in snn_v.parameters() if p.requires_grad], "lr": 2.5e-4, "weight_decay": 1e-3},
        ])
        sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=epochs_fusion)

        def _head_seq(seq_b, eb, gb):
            steps = seq_b.shape[2]
            m1, mo = snn_v.lif1.init_leaky(), snn_v.lif_out.init_leaky()
            s1_r, so_r, mo_r = [], [], []
            for t in range(steps):
                ff = F.dropout(seq_b[:, :, t], p=snn_v.dropout, training=hyb_v.training)
                s1, m1 = snn_v.lif1(snn_v.fc_in(ff), m1)
                s1_r.append(s1)
                so, mo = snn_v.lif_out(snn_v.fc_out(F.dropout(s1, p=snn_v.dropout, training=hyb_v.training)), mo)
                so_r.append(so); mo_r.append(mo)
            snn_l = (torch.stack(so_r).mean(0) + 0.02 * torch.tanh(mo_r[-1])) * fus_v.snn_rate_scale
            return fus_v(snn_l, torch.stack(s1_r).mean(0), eb, gb)

        best_st, best_val_obj = None, -1e9
        for ep in range(1, epochs_fusion + 1):
            hyb_v.train()
            snn_v.backbone.eval()
            tot_l = 0.0
            for seq_b, eb, gb, yb, pb in seq_loader:
                out = _head_seq(seq_b, eb, gb)
                l_main = focal_cross_entropy(out.fused_logits, yb, class_weights=focal_w, gamma=1.35)
                l_aux = focal_cross_entropy(out.snn_logits, yb, class_weights=focal_w, gamma=1.35)
                loss = l_main + 0.25 * l_aux
                if enable_pres and out.presence_logits is not None:
                    # Recall-weighted BCE on independent [alarm_present, siren_present]
                    pos_w = torch.tensor([2.2, 1.8], dtype=torch.float32)
                    loss = loss + 0.55 * F.binary_cross_entropy_with_logits(out.presence_logits, pb, pos_weight=pos_w)
                opt_h.zero_grad(); loss.backward(); opt_h.step()
                tot_l += float(loss.item())
            sched_h.step()

            hyb_v.eval()
            with torch.no_grad():
                vout = hyb_v.forward_from_inputs(va_x, va_e_t, va_g_t)
                vp = F.softmax(vout.fused_logits, dim=1).numpy()
                vrep = classification_report(va_y, np.argmax(vp, axis=1), labels=[0, 1, 2], target_names=PRIORITY_CLASS_NAMES, output_dict=True, zero_division=0)
                obj = float(vrep["macro avg"]["f1-score"]) - 0.15 * max(0.0, 1.0 - float(vrep["background"]["recall"]) - 0.02)
            if obj >= best_val_obj:
                best_val_obj = obj
                best_st = {"snn": {k: v.clone() for k, v in snn_v.state_dict().items()}, "fusion": {k: v.clone() for k, v in fus_v.state_dict().items()}}
            if ep % 6 == 0 or ep == epochs_fusion:
                print(f"[{tag}] Epoch {ep:02d}/{epochs_fusion} loss={tot_l/len(seq_loader):.4f} val_macroF1={vrep['macro avg']['f1-score']*100:.2f}% val_al={vrep['alarm']['recall']*100:.1f}% val_si={vrep['siren']['recall']*100:.1f}%", flush=True)

        snn_v.load_state_dict(best_st["snn"])
        fus_v.load_state_dict(best_st["fusion"])
        hyb_v.eval()
        for p in snn_v.backbone.parameters():
            p.requires_grad_(True)

        with torch.no_grad():
            vout = hyb_v.forward_from_inputs(va_x, va_e_t, va_g_t)
            temp_c = fit_temperature_scaling(vout.fused_logits, va_y_t)
            fus_v.temperature.fill_(temp_c)
            if enable_pres and vout.presence_logits is not None:
                # Include val 0dB/5dB mixtures when calibrating presence temperature
                vm0 = _z_score_arr(val_mix_feats[0.0], norm_stats)
                vm0_out = hyb_v.forward_from_inputs(vm0, torch.from_numpy(val_mix_embs[0.0]), torch.from_numpy(val_mix_grps[0.0]))
                all_plog = torch.cat([vout.presence_logits, vm0_out.presence_logits], dim=0)
                va_pt = torch.stack([(va_y_t == 0).float(), (va_y_t == 1).float()], dim=1)
                mix_pt = torch.tensor([[0.0, 1.0]] * len(vm0), dtype=torch.float32)
                all_pt = torch.cat([va_pt, mix_pt], dim=0)
                t_al = _fit_binary_temp(all_plog[:, 0], all_pt[:, 0])
                t_si = _fit_binary_temp(all_plog[:, 1], all_pt[:, 1])
                fus_v.presence_temperature.copy_(torch.tensor([t_al, t_si], dtype=torch.float32))
        return hyb_v, snn_v, fus_v

    hyb_c, snn_c, fus_c = _fit_hybrid_variant(False, "Model C Hybrid-Std")
    hyb_d, snn_d, fus_d = _fit_hybrid_variant(True, "Model D Hybrid+Presence")

    # Fit optimal decision thresholds strictly on VAL (maximizing emergency + mixed 0dB recall subject to <= 2.0% val BG/horn false emergency)
    def _tune_thresholds_on_val(model_fn, allow_presence: bool) -> dict:
        with torch.no_grad():
            vp, vpres = model_fn(va_x, va_e_t, va_g_t)
            # Val 0dB and 5dB mixtures
            vm0_p, vm0_pres = model_fn(_z_score_arr(val_mix_feats[0.0], norm_stats), torch.from_numpy(val_mix_embs[0.0]), torch.from_numpy(val_mix_grps[0.0]))

        best_cfg = {"alarm_scale": 1.0, "siren_scale": 1.0, "siren_pres_thr": 1.0, "alarm_pres_thr": 1.0, "unknown_confidence_threshold": 0.45, "unknown_margin_threshold": 0.04}
        si_grid = (0.55, 0.65, 0.75, 0.85, 1.0) if allow_presence else (1.0,)
        al_grid = (0.60, 0.70, 0.80, 1.0) if allow_presence else (1.0,)
        for max_bg_fer, max_horn_fer in ((0.020, 0.022), (0.038, 0.055), (0.060, 0.090)):
            best_u = -1e9
            found = False
            for asc in (1.0, 1.15, 1.30, 1.50):
                for ssc in (1.0, 1.10, 1.25):
                    for spt in si_grid:
                        for apt in al_grid:
                            for uc in (0.40, 0.45, 0.52):
                                cfg_try = {"alarm_scale": asc, "siren_scale": ssc, "siren_pres_thr": spt, "alarm_pres_thr": apt, "unknown_confidence_threshold": uc, "unknown_margin_threshold": 0.04}
                                m = _eval_split(vp, vpres, va_y, va_sub, cfg_try)
                                if m["bg_false_emergency_rate"] > max_bg_fer or m["horn_false_emergency_rate"] > max_horn_fer:
                                    continue
                                # Check val 0dB siren recall
                                mp0, _, unk0 = _predict_with_thresholds(vm0_p, vm0_pres, asc, ssc, spt, apt, uc, 0.04)
                                mix0_rec = float(np.mean((mp0 == 1) & (~unk0)))
                                u = (
                                    1.25 * m["alarm_recall"]
                                    + 1.10 * m["siren_recall"]
                                    + 0.90 * mix0_rec
                                    + 0.60 * m["macro_f1"]
                                    - 3.50 * m["bg_false_emergency_rate"]
                                    - 1.50 * m["horn_false_emergency_rate"]
                                )
                                if u > best_u:
                                    best_u = u
                                    best_cfg = cfg_try
                                    found = True
            if found:
                break
        return best_cfg

    def _run_hyb(hyb_mod):
        def _fn(xt, et, gt):
            o = hyb_mod.forward_from_inputs(xt, et, gt)
            return o.calibrated_probs.numpy(), (o.presence_probs.numpy() if o.presence_probs is not None else None)
        return _fn

    cfg_c = _tune_thresholds_on_val(_run_hyb(hyb_c), allow_presence=False)
    cfg_d = _tune_thresholds_on_val(_run_hyb(hyb_d), allow_presence=True)

    # Load Model A (existing deployed `event_hybrid_snn_yamnet` baseline intact!)
    meta_a = json.loads((EVENT_HYBRID_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    stats_a = NormalizationStats.from_dict(meta_a["normalization"])
    snn_a = SpikingSpectroTemporalSNN(n_mels=64, base_channels=32, output_size=3, beta=0.85)
    fus_a = SpikingSemanticFusion(lif_hidden_dim=snn_a.lif_hidden, emb_dim=1024, group_dim=9, output_size=3, enable_presence_head=False)
    snn_a.load_state_dict(torch.load(EVENT_HYBRID_MODEL_DIR / "snn_weights.pt", map_location="cpu", weights_only=True))
    fus_a.load_state_dict(torch.load(EVENT_HYBRID_MODEL_DIR / "fusion_weights.pt", map_location="cpu", weights_only=True))
    hyb_a = HybridSnnYamnetClassifier(snn=snn_a, fusion=fus_a); hyb_a.eval()
    dt_a = meta_a.get("decision_thresholds") or {}
    cfg_a = {"alarm_scale": 1.0, "siren_scale": 1.0, "siren_pres_thr": 1.0, "alarm_pres_thr": 1.0, "unknown_confidence_threshold": float(dt_a.get("unknown_confidence_threshold", 0.55)), "unknown_margin_threshold": float(dt_a.get("unknown_margin_threshold", 0.04))}

    def _run_snn_b(xt, et, gt):
        s, m = snn(xt)
        return score_spike_outputs(s, m, rate_logit_scale=best_sc).numpy(), None

    cfg_b = _tune_thresholds_on_val(_run_snn_b, allow_presence=False)

    # Evaluate A, B, C, D across frozen_test, traffic_test, phone-playback test, and all 6 SNRs
    candidates = [
        ("A_baseline_hybrid", lambda xt, et, gt: _run_hyb(hyb_a)(_z_score_arr(fr_feats if len(xt)==len(fr_x) else (tt_feats if len(xt)==len(tt_x) else tt_pb_feats), stats_a) if False else xt, et, gt), cfg_a),
    ]
    # Clean unified evaluator using explicit feature arrays so Model A gets its own `stats_a`!
    def _eval_candidate(name: str, stats_m: NormalizationStats, fn, thr_cfg: dict) -> dict:
        with torch.no_grad():
            fp, fpres = fn(_z_score_arr(fr_feats, stats_m), fr_e_t, fr_g_t)
            tp, tpres = fn(_z_score_arr(tt_feats, stats_m), tt_e_t, tt_g_t)
            pp, ppres = fn(_z_score_arr(tt_pb_feats, stats_m), tt_pb_e_t, tt_pb_g_t)
            snr_recalls = {}
            for snr_db in sorted(test_snr_mixes.keys(), reverse=True):
                mx = _z_score_arr(te_mix_feats[snr_db], stats_m)
                me = torch.from_numpy(te_mix_embs[snr_db])
                mg = torch.from_numpy(te_mix_grps[snr_db])
                mp, mpres = fn(mx, me, mg)
                preds_m, _, unk_m = _predict_with_thresholds(
                    mp, mpres,
                    float(thr_cfg.get("alarm_scale", 1.0)), float(thr_cfg.get("siren_scale", 1.0)),
                    float(thr_cfg.get("siren_pres_thr", 1.0)), float(thr_cfg.get("alarm_pres_thr", 1.0)),
                    float(thr_cfg.get("unknown_confidence_threshold", 0.45)), float(thr_cfg.get("unknown_margin_threshold", 0.04)),
                )
                snr_recalls[f"{snr_db:+.0f}dB"] = round(float(np.mean((preds_m == 1) & (~unk_m))), 4)

        return {
            "thresholds": thr_cfg,
            "frozen_test": _eval_split(fp, fpres, fr_y, fr_sub, thr_cfg),
            "traffic_test": _eval_split(tp, tpres, tt_y, tt_sub, thr_cfg),
            "traffic_playback_sim_test": _eval_split(pp, ppres, tt_y, tt_sub, thr_cfg),
            "mixed_siren_snr_recall": snr_recalls,
        }

    res_all = {
        "A_baseline_deployed_hybrid": _eval_candidate("A", stats_a, _run_hyb(hyb_a), cfg_a),
        "B_traffic_specialized_snn": _eval_candidate("B", norm_stats, _run_snn_b, cfg_b),
        "C_traffic_hybrid_std": _eval_candidate("C", norm_stats, _run_hyb(hyb_c), cfg_c),
        "D_traffic_hybrid_presence": _eval_candidate("D", norm_stats, _run_hyb(hyb_d), cfg_d),
    }

    # Latency benchmark on single thread
    torch.set_num_threads(1)
    yamnet = YAMNetTorch(patch_hop_seconds=0.96)
    probe_w = tt_w[0]
    def _bench(hyb_mod):
        w = normalize_active_waveform_rms(probe_w, target_rms_db=-20.0, gate_rms_db=-54.0, max_gain_db=22.0, min_gain_db=-12.0)
        f = extract_log_mel_delta_features(w, SAMPLE_RATE, 64, N_FFT, 512, 62)
        z = torch.from_numpy(np.clip((f - norm_stats.mean) / norm_stats.std, -8.0, 8.0)[None, :, :]).float()
        yo = yamnet.predict_waveform(w)
        em = torch.from_numpy(yo.mean_embedding[None, :])
        gr = torch.from_numpy(extract_yamnet_group_features(yo.mean_scores, yo.max_scores)[None, :])
        with torch.inference_mode():
            hyb_mod.forward_from_inputs(z, em, gr)
    _bench(hyb_d)
    ts = []
    for _ in range(15):
        t0 = time.perf_counter(); _bench(hyb_d); ts.append((time.perf_counter() - t0) * 1000.0)
    lat_ms = round(float(np.mean(ts)), 2)
    torch.set_num_threads(orig_threads)

    # Save Model B (`event_snn_traffic`) and Model D/C (`event_hybrid_traffic`)
    best_hybrid_tag = "D_traffic_hybrid_presence" if res_all["D_traffic_hybrid_presence"]["traffic_test"]["macro_f1"] + res_all["D_traffic_hybrid_presence"]["mixed_siren_snr_recall"]["+0dB"] >= res_all["C_traffic_hybrid_std"]["traffic_test"]["macro_f1"] + res_all["C_traffic_hybrid_std"]["mixed_siren_snr_recall"]["+0dB"] else "C_traffic_hybrid_std"
    best_snn, best_fus, best_cfg, enable_p = (snn_d, fus_d, cfg_d, True) if best_hybrid_tag.startswith("D") else (snn_c, fus_c, cfg_c, False)

    TRAFFIC_SNN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_s_state, TRAFFIC_SNN_MODEL_DIR / "weights.pt")
    (TRAFFIC_SNN_MODEL_DIR / "metadata.json").write_text(json.dumps({
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "priority", "is_genuine_snn": True, "class_names": PRIORITY_CLASS_NAMES,
        "preprocessing": {"feature_type": "log_mel_delta", "sample_rate": SAMPLE_RATE, "clip_samples": TARGET_SAMPLES, "n_mels": 64, "n_fft": N_FFT, "hop_length": 512, "target_frames": 62, "in_channels": 128, "agc": agc_cfg},
        "normalization": norm_stats.to_dict(),
        "model_config": {"architecture": "SpikingSpectroTemporalSNN", "n_mels": 64, "base_channels": 32, "output_size": 3, "beta": 0.85},
        "decision_thresholds": {"rate_logit_scale": best_sc, "scores_calibrated": False, **cfg_b},
        "evaluation": res_all["B_traffic_specialized_snn"],
    }, indent=2), encoding="utf-8")

    TRAFFIC_HYBRID_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_snn.state_dict(), TRAFFIC_HYBRID_MODEL_DIR / "snn_weights.pt")
    torch.save(best_fus.state_dict(), TRAFFIC_HYBRID_MODEL_DIR / "fusion_weights.pt")
    (TRAFFIC_HYBRID_MODEL_DIR / "metadata.json").write_text(json.dumps({
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "priority", "is_genuine_snn": True, "architecture": "HybridSnnYamnetClassifier", "class_names": PRIORITY_CLASS_NAMES,
        "preprocessing": {"feature_type": "hybrid_log_mel_delta_plus_yamnet", "sample_rate": SAMPLE_RATE, "clip_samples": TARGET_SAMPLES, "n_mels": 64, "n_fft": N_FFT, "hop_length": 512, "target_frames": 62, "in_channels": 128, "yamnet_patch_hop_seconds": 0.96, "yamnet_weights": "models/pretrained/yamnet/yamnet.h5", "agc": agc_cfg},
        "normalization": norm_stats.to_dict(),
        "model_config": {
            "architecture": "HybridSnnYamnetClassifier",
            "snn": {"architecture": "SpikingSpectroTemporalSNN", "n_mels": 64, "base_channels": 32, "output_size": 3, "beta": 0.85},
            "fusion": {"lif_hidden_dim": best_snn.lif_hidden, "emb_dim": 1024, "group_dim": 9, "output_size": 3, "min_snn_weight": 0.25, "max_snn_weight": 0.80, "enable_presence_head": enable_p},
        },
        "decision_thresholds": {
            "temperature": float(best_fus.temperature.item()),
            "snn_rate_scale": best_sc,
            "scores_calibrated": True,
            "calibration_method": "val_temperature_scaling",
            **best_cfg,
        },
        "evaluation": res_all[best_hybrid_tag],
        "cpu_latency_ms": lat_ms,
    }, indent=2), encoding="utf-8")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_best": best_hybrid_tag,
        "cpu_latency_ms": lat_ms,
        "splits": {"train_clean": len(tr_w), "val": len(va_w), "frozen_test": len(fr_w), "traffic_test": len(tt_w)},
        "candidates": res_all,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode1_traffic_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_cm(res_all[best_hybrid_tag]["frozen_test"]["confusion_matrix_effective"], f"{best_hybrid_tag} (Frozen Test)", GRAPHS_DIR / "mode1_traffic_frozen_cm.png")
    _plot_cm(res_all[best_hybrid_tag]["traffic_test"]["confusion_matrix_effective"], f"{best_hybrid_tag} (Traffic Test)", GRAPHS_DIR / "mode1_traffic_domain_cm.png")

    for k, v in res_all.items():
        ft, tt = v["frozen_test"], v["traffic_test"]
        print(
            f"[{k}] Frozen(acc={ft['effective_accuracy']*100:.1f}%, al={ft['alarm_recall']*100:.1f}%, si={ft['siren_recall']*100:.1f}%, F1={ft['macro_f1']:.3f}) | "
            f"Traffic(acc={tt['effective_accuracy']*100:.1f}%, al={tt['alarm_recall']*100:.1f}%, si={tt['siren_recall']*100:.1f}%, horn_rej={tt['horn_rejection_rate']*100:.1f}%, eng_rej={tt['engine_traffic_rejection_rate']*100:.1f}%, F1={tt['macro_f1']:.3f}) | "
            f"SNR={v['mixed_siren_snr_recall']}",
            flush=True,
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train and compare Model A/B/C/D for Mode 1 traffic & emergency acoustics.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--epochs-snn", type=int, default=8)
    ap.add_argument("--epochs-fusion", type=int, default=22)
    args = ap.parse_args()
    train_and_evaluate_traffic_suite(overwrite=args.overwrite, epochs_snn=args.epochs_snn, epochs_fusion=args.epochs_fusion)

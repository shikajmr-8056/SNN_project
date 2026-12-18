"""Phase 2 & 3 training pipeline: Domain-augmented Distilled SNN + Calibrated Hybrid YAMNet-SNN."""

import argparse
from collections import Counter
import json
import pathlib
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve
from sklearn.metrics import classification_report, confusion_matrix
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from acoustic_snn.datasets.manifest_dataset import (
    compute_source_group_key,
    load_manifest_rows,
    split_rows_by_source_group,
)
from acoustic_snn.networks.hybrid_classifier import (
    HybridSnnYamnetClassifier,
    SpikingSemanticFusion,
    YamnetProbeClassifier,
    expected_calibration_error,
    fit_temperature_scaling,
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
    EVENT_PRIORITY_MODEL_DIR,
    EVENT_V4_DISTILLED_MODEL_DIR,
    GRAPHS_DIR,
    MODE1_MANIFEST_PATH,
    N_FFT,
    PRIORITY_CLASS_NAMES,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def _augment_waveform_for_domain(
    wav: np.ndarray,
    bg_pool: list[np.ndarray],
    rng: np.random.Generator,
    is_target_event: bool,
) -> np.ndarray:
    """Apply realistic room, phone-playback/INMP441 EQ, noise, reverb, time-shift, and gain transforms."""
    x = wav.astype(np.float32, copy=True)

    # 1. Simulate quiet vs close microphone gain prior to AGC
    gain_db = float(rng.uniform(-18.0, 4.0))
    x *= float(10.0 ** (gain_db / 20.0))

    # 2. Circular / edge time shift
    if rng.random() < 0.75:
        shift = int(rng.integers(-5600, 5601))  # +-0.35 s
        if shift != 0:
            x = np.roll(x, shift)

    # 3. Synthetic early-reflection + exponential room impulse response
    if rng.random() < 0.65:
        rt_sec = float(rng.uniform(0.10, 0.42))
        ir_len = int(SAMPLE_RATE * rt_sec)
        t = np.arange(ir_len, dtype=np.float32) / float(SAMPLE_RATE)
        decay = np.exp(-6.9 * t / max(rt_sec, 0.05))
        rir = rng.standard_normal(ir_len).astype(np.float32) * decay * 0.22
        rir[0] = 1.0
        for tap_ms in (int(rng.uniform(6, 18)), int(rng.uniform(22, 48))):
            tap_idx = min(ir_len - 1, tap_ms * SAMPLE_RATE // 1000)
            rir[tap_idx] += float(rng.uniform(0.18, 0.45))
        rir /= float(np.sqrt(np.sum(rir ** 2)) + 1e-8)
        x = fftconvolve(x, rir, mode="full")[: x.shape[0]].astype(np.float32)

    # 4. Phone-speaker + INMP441 acoustic frequency response tilt (smooth FFT EQ)
    if rng.random() < 0.70:
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / SAMPLE_RATE).astype(np.float32)
        low_tilt = float(rng.uniform(-6.0, 2.0))   # speaker bass roll-off
        high_tilt = float(rng.uniform(-4.0, 4.0))  # room air / MEMS HF resonance
        eq_db = np.zeros_like(freqs)
        eq_db += low_tilt * np.exp(-freqs / 350.0)
        eq_db += high_tilt * np.clip((freqs - 2000.0) / 5000.0, 0.0, 1.0)
        spec *= (10.0 ** (eq_db / 20.0)).astype(np.float32)
        x = np.fft.irfft(spec, n=x.shape[0]).astype(np.float32)

    # 5. Real training-split ambient background noise mixing (zero val/test leakage)
    if bg_pool and rng.random() < 0.75:
        bg = bg_pool[int(rng.integers(0, len(bg_pool)))]
        snr_db = float(rng.uniform(5.0, 20.0) if is_target_event else rng.uniform(0.0, 12.0))
        sig_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
        bg_rms = float(np.sqrt(np.mean(bg ** 2)) + 1e-9)
        if sig_rms > 1e-5 and bg_rms > 1e-6:
            scale = (sig_rms / (10.0 ** (snr_db / 20.0))) / bg_rms
            x = x + bg * float(scale)

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def _extract_snn_and_yamnet_cache(
    waveforms: list[np.ndarray],
    yamnet: YAMNetTorch,
    agc_cfg: dict,
    batch_size: int = 64,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Apply shared AGC, extract raw Log-Mel+delta features `(128, 62)` and YAMNet embeddings + group priors."""
    agc_wavs = [
        normalize_active_waveform_rms(
            w,
            target_rms_db=float(agc_cfg["target_rms_db"]),
            gate_rms_db=float(agc_cfg["gate_rms_db"]),
            max_gain_db=float(agc_cfg["max_gain_db"]),
        )
        for w in waveforms
    ]
    snn_feats = [
        extract_log_mel_delta_features(w, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        for w in agc_wavs
    ]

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


def _z_score_feats(feats: list[np.ndarray], stats: NormalizationStats) -> torch.Tensor:
    arr = np.stack([np.clip((f - stats.mean) / stats.std, -8.0, 8.0) for f in feats]).astype(np.float32)
    return torch.from_numpy(arr)


def _compute_metrics_from_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: list[str],
    conf_thr: float = 0.0,
    margin_thr: float = 0.0,
) -> dict:
    preds = np.argmax(probs, axis=1)
    top1 = np.max(probs, axis=1)
    sorted_p = np.sort(probs, axis=1)[:, ::-1]
    margins = sorted_p[:, 0] - (sorted_p[:, 1] if probs.shape[1] > 1 else 0.0)

    cm = confusion_matrix(y_true, preds, labels=list(range(len(class_names))))
    rep = classification_report(
        y_true, preds, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0
    )

    al_i = class_names.index("alarm")
    si_i = class_names.index("siren")
    bg_i = class_names.index("background")
    al_m = y_true == al_i
    si_m = y_true == si_i
    bg_m = y_true == bg_i

    accepted = (top1 >= conf_thr) & (margins >= margin_thr)
    gated_acc = float((y_true[accepted] == preds[accepted]).mean()) if np.any(accepted) else 0.0

    # Gated false emergency rate on background (only alerts predicted as alarm/siren after unknown gate)
    accepted_pred_emerg = accepted & ((preds == al_i) | (preds == si_i))
    raw_false_emerg_bg = int((bg_m & ((preds == al_i) | (preds == si_i))).sum())
    gated_false_emerg_bg = int((bg_m & accepted_pred_emerg).sum())

    return {
        "accuracy": round(float(np.mean(y_true == preds)), 4),
        "macro_f1": round(float(rep["macro avg"]["f1-score"]), 4),
        "ece": round(expected_calibration_error(probs, y_true), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": rep,
        "alarm_recall": round(float(rep["alarm"]["recall"]), 4),
        "siren_recall": round(float(rep["siren"]["recall"]), 4),
        "background_recall": round(float(rep["background"]["recall"]), 4),
        "alarm_missed": int((al_m & (preds != al_i)).sum()),
        "alarm_total": int(al_m.sum()),
        "siren_missed": int((si_m & (preds != si_i)).sum()),
        "siren_total": int(si_m.sum()),
        "raw_false_emergency_on_background": raw_false_emerg_bg,
        "raw_false_emergency_rate_bg": round(raw_false_emerg_bg / max(int(bg_m.sum()), 1), 4),
        "gated_false_emergency_on_background": gated_false_emerg_bg,
        "gated_false_emergency_rate_bg": round(gated_false_emerg_bg / max(int(bg_m.sum()), 1), 4),
        "unknown_gate": {
            "confidence_threshold": conf_thr,
            "margin_threshold": margin_thr,
            "accepted_coverage": round(float(np.mean(accepted)), 4),
            "accepted_accuracy": round(gated_acc, 4),
        },
    }


def _select_unknown_thresholds_on_val(probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    preds = np.argmax(probs, axis=1)
    top1 = np.max(probs, axis=1)
    sorted_p = np.sort(probs, axis=1)[:, ::-1]
    margins = sorted_p[:, 0] - (sorted_p[:, 1] if probs.shape[1] > 1 else 0.0)
    correct = preds == y_true

    best_conf, best_marg, best_score = 0.42, 0.06, -1e9
    for c in (0.38, 0.42, 0.46, 0.50, 0.55):
        for m in (0.04, 0.08, 0.12):
            mask = (top1 >= c) & (margins >= m)
            cov = float(np.mean(mask))
            if cov < 0.70:
                continue
            acc = float(np.mean(correct[mask]))
            util = acc + 0.25 * cov
            if util > best_score:
                best_score = util
                best_conf, best_marg = c, m
    return float(best_conf), float(best_marg)


def _measure_single_clip_latency(fn, n_runs: int = 12) -> float:
    fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 2)


def _plot_comparison_cms(results_dict: dict[str, dict], class_names: list[str], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(results_dict), figsize=(4.5 * len(results_dict), 4.2))
    if len(results_dict) == 1:
        axes = [axes]
    for ax, (title, m) in zip(axes, results_dict.items()):
        arr = np.asarray(m["confusion_matrix"])
        ax.imshow(arr, cmap="Blues")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_title(f"{title}\nAcc {m['accuracy']*100:.1f}% | ECE {m['ece']:.3f}", fontsize=9)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_mode1_hybrid_suite(
    manifest_path: pathlib.Path = MODE1_MANIFEST_PATH,
    distilled_snn_dir: pathlib.Path = EVENT_V4_DISTILLED_MODEL_DIR,
    hybrid_dir: pathlib.Path = EVENT_HYBRID_MODEL_DIR,
    epochs_snn: int = 12,
    epochs_fusion: int = 20,
    batch_size: int = 96,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    if (hybrid_dir / "fusion_weights.pt").exists() and not overwrite:
        raise FileExistsError(f"Hybrid checkpoint already exists at {hybrid_dir}. Pass --overwrite.")

    orig_threads = torch.get_num_threads()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    rows = load_manifest_rows(manifest_path, valid_labels=PRIORITY_CLASS_NAMES)
    train_rows, val_rows, test_rows = split_rows_by_source_group(
        rows, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed, label_key="project_label"
    )
    assert not ({compute_source_group_key(r) for r in train_rows} & {compute_source_group_key(r) for r in val_rows})
    assert not ({compute_source_group_key(r) for r in train_rows} & {compute_source_group_key(r) for r in test_rows})
    assert not ({compute_source_group_key(r) for r in val_rows} & {compute_source_group_key(r) for r in test_rows})

    label_to_idx = {c: i for i, c in enumerate(PRIORITY_CLASS_NAMES)}
    agc_cfg = {"enabled": True, "target_rms_db": -20.0, "gate_rms_db": -54.0, "max_gain_db": 22.0, "min_gain_db": -12.0}

    def _load_wavs(rs: list[dict]) -> tuple[list[np.ndarray], np.ndarray]:
        wavs, ys = [], []
        for r in rs:
            sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"].strip()), dtype="float32", always_2d=False)
            wavs.append(prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES))
            ys.append(label_to_idx[r["project_label"].strip()])
        return wavs, np.asarray(ys, dtype=np.int64)

    cache_file = pathlib.Path(
        "C:/Users/MOHAMMED SHIKAJ M R/.gemini/antigravity/brain/72ae67b0-5954-4ccd-a18e-35c8150ade75/scratch/hybrid_mode1_cache.npz"
    )
    te_wavs, te_y = _load_wavs(test_rows)
    if cache_file.is_file():
        print(f"[Hybrid Mode 1] Loading cached features from {cache_file}...", flush=True)
        zcache = np.load(str(cache_file))
        tr_snn_feats = [x for x in zcache["tr_snn_feats"]]
        tr_embs = zcache["tr_embs"]
        tr_groups = zcache["tr_groups"]
        tr_y_all = zcache["tr_y_all"]
        n_clean_tr = int(zcache["n_clean_tr"])
        va_snn_feats = [x for x in zcache["va_snn_feats"]]
        va_embs = zcache["va_embs"]
        va_groups = zcache["va_groups"]
        va_y = zcache["va_y"]
        te_snn_feats = [x for x in zcache["te_snn_feats"]]
        te_embs = zcache["te_embs"]
        te_groups = zcache["te_groups"]
        te_y = zcache["te_y"]
    else:
        print(f"[Hybrid Mode 1] Loading audio waveforms (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)})...", flush=True)
        tr_wavs_clean, tr_y_clean = _load_wavs(train_rows)
        va_wavs, va_y = _load_wavs(val_rows)
        n_clean_tr = len(tr_wavs_clean)

        bg_pool_train = [w for w, y in zip(tr_wavs_clean, tr_y_clean) if y == label_to_idx["background"]]

        # Build source-isolated domain-augmented training set (extra diversity for minority alarm & siren)
        aug_wavs: list[np.ndarray] = list(tr_wavs_clean)
        aug_ys: list[int] = list(tr_y_clean.tolist())
        aug_copies_by_cls = {label_to_idx["alarm"]: 3, label_to_idx["siren"]: 2, label_to_idx["background"]: 1}
        for w, y in zip(tr_wavs_clean, tr_y_clean):
            for _ in range(aug_copies_by_cls[int(y)]):
                aug_wavs.append(_augment_waveform_for_domain(w, bg_pool_train, rng, is_target_event=(y != label_to_idx["background"])))
                aug_ys.append(int(y))
        tr_y_all = np.asarray(aug_ys, dtype=np.int64)

        print(
            f"[Hybrid Mode 1] Augmented train size={len(aug_wavs)} "
            f"(counts={dict(Counter(PRIORITY_CLASS_NAMES[i] for i in aug_ys))}). Extracting YAMNet & Log-Mel features...",
            flush=True,
        )
        t_feat0 = time.perf_counter()
        # Pin 1 thread strictly for depthwise-heavy YAMNet extraction, then restore multi-thread PyTorch for SNN training
        torch.set_num_threads(1)
        print(f"[Hybrid Mode 1] Extracting train features ({len(aug_wavs)} clips)...", flush=True)
        yamnet = YAMNetTorch(patch_hop_seconds=0.96)
        tr_snn_feats, tr_embs, tr_groups = _extract_snn_and_yamnet_cache(aug_wavs, yamnet, agc_cfg, batch_size=32)
        print(f"[Hybrid Mode 1] Extracting val/test features ({len(va_wavs)} + {len(te_wavs)} clips)...", flush=True)
        va_snn_feats, va_embs, va_groups = _extract_snn_and_yamnet_cache(va_wavs, yamnet, agc_cfg, batch_size=32)
        te_snn_feats, te_embs, te_groups = _extract_snn_and_yamnet_cache(te_wavs, yamnet, agc_cfg, batch_size=32)
        torch.set_num_threads(orig_threads)
        print(f"[Hybrid Mode 1] Feature extraction finished in {time.perf_counter() - t_feat0:.1f}s.", flush=True)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(cache_file),
            tr_snn_feats=np.stack(tr_snn_feats),
            tr_embs=tr_embs,
            tr_groups=tr_groups,
            tr_y_all=tr_y_all,
            n_clean_tr=np.asarray(n_clean_tr),
            va_snn_feats=np.stack(va_snn_feats),
            va_embs=va_embs,
            va_groups=va_groups,
            va_y=va_y,
            te_snn_feats=np.stack(te_snn_feats),
            te_embs=te_embs,
            te_groups=te_groups,
            te_y=te_y,
        )

    # Fit NormalizationStats strictly on training features
    norm_stats = fit_normalization_stats(tr_snn_feats[:n_clean_tr])
    tr_x_snn = _z_score_feats(tr_snn_feats, norm_stats)
    va_x_snn = _z_score_feats(va_snn_feats, norm_stats)
    te_x_snn = _z_score_feats(te_snn_feats, norm_stats)

    tr_emb_t = torch.from_numpy(tr_embs)
    tr_grp_t = torch.from_numpy(tr_groups)
    tr_y_t = torch.from_numpy(tr_y_all)

    va_emb_t = torch.from_numpy(va_embs)
    va_grp_t = torch.from_numpy(va_groups)
    va_y_t = torch.from_numpy(va_y)

    te_emb_t = torch.from_numpy(te_embs)
    te_grp_t = torch.from_numpy(te_groups)

    # ------------------------------------------------------------------
    # Model A: YAMNet-only reference probe (for Phase 2 ablation & KD teacher)
    # ------------------------------------------------------------------
    cls_counts = np.bincount(tr_y_all, minlength=3).astype(np.float64)
    cls_weights_np = (cls_counts.sum() / (3.0 * np.maximum(cls_counts, 1.0))) ** 0.55
    sample_w_tr = cls_weights_np[tr_y_all]
    tr_ds_ym = TensorDataset(tr_x_snn, tr_emb_t, tr_grp_t, tr_y_t)
    sampler = WeightedRandomSampler(sample_w_tr.tolist(), num_samples=len(tr_ds_ym), replacement=True)
    tr_loader = DataLoader(tr_ds_ym, batch_size=batch_size, sampler=sampler)

    probe = YamnetProbeClassifier(emb_dim=1024, group_dim=9, output_size=3, dropout=0.35)
    opt_p = torch.optim.AdamW(probe.parameters(), lr=1.2e-3, weight_decay=2e-3)
    best_p_state, best_p_loss = None, 1e9
    for ep in range(1, 19):
        probe.train()
        for _, eb, gb, yb in tr_loader:
            loss = F.cross_entropy(probe(eb, gb), yb, label_smoothing=0.03)
            opt_p.zero_grad()
            loss.backward()
            opt_p.step()
        probe.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(probe(va_emb_t, va_grp_t), va_y_t).item())
        if vl < best_p_loss:
            best_p_loss = vl
            best_p_state = {k: v.clone() for k, v in probe.state_dict().items()}
    assert best_p_state is not None
    probe.load_state_dict(best_p_state)
    probe.eval()
    with torch.no_grad():
        va_ym_logits = probe(va_emb_t, va_grp_t)
        te_ym_logits = probe(te_emb_t, te_grp_t)
        tr_ym_logits = probe(tr_emb_t, tr_grp_t)
    t_ym = fit_temperature_scaling(va_ym_logits, va_y_t)
    probe.temperature.fill_(t_ym)
    va_ym_probs = F.softmax(va_ym_logits / t_ym, dim=1).numpy()
    te_ym_probs = F.softmax(te_ym_logits / t_ym, dim=1).numpy()
    ym_conf_thr, ym_marg_thr = _select_unknown_thresholds_on_val(va_ym_probs, va_y)
    ym_metrics = _compute_metrics_from_probs(te_ym_probs, te_y, PRIORITY_CLASS_NAMES, ym_conf_thr, ym_marg_thr)
    print(f"[YAMNet-only ref] T={t_ym:.3f} test_acc={ym_metrics['accuracy']*100:.2f}% alarm_rec={ym_metrics['alarm_recall']*100:.1f}% siren_rec={ym_metrics['siren_recall']*100:.1f}% ECE={ym_metrics['ece']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Model B: Augmented + Knowledge-Distilled SNN-only (`event_snn_v4_distilled`)
    # ------------------------------------------------------------------
    snn = SpikingSpectroTemporalSNN(n_mels=64, base_channels=32, output_size=3, beta=0.85, dropout=0.22)
    opt_s = torch.optim.AdamW(snn.parameters(), lr=1.3e-3, weight_decay=1e-3)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs_snn)
    kd_loader = DataLoader(TensorDataset(tr_x_snn, tr_ym_logits.detach(), tr_y_t), batch_size=batch_size, sampler=sampler)

    best_s_state, best_s_score = None, -1.0
    for ep in range(1, epochs_snn + 1):
        snn.train()
        tot_l = 0.0
        for xb, tlog, yb in kd_loader:
            # Mild train-only SpecAugment inside batch
            if ep > 2:
                xb = xb.clone()
                if rng.random() < 0.4:
                    t0 = int(rng.integers(0, 52))
                    xb[:, :, t0 : t0 + 6] = 0.0
            spk_out, mem_out = snn(xb)
            rates = spk_out.mean(dim=0)
            s_logits = (rates + 0.02 * torch.tanh(mem_out[-1])) * 6.0
            loss_ce = F.cross_entropy(s_logits, yb, label_smoothing=0.03)
            # Soft Knowledge Distillation from frozen YAMNet teacher probe
            t_probs_kd = F.softmax(tlog / 2.0, dim=1)
            loss_kd = F.kl_div(F.log_softmax(s_logits / 2.0, dim=1), t_probs_kd, reduction="batchmean") * 4.0
            loss = 0.65 * loss_ce + 0.35 * loss_kd
            opt_s.zero_grad()
            loss.backward()
            opt_s.step()
            tot_l += float(loss.item())
        sched_s.step()

        snn.eval()
        with torch.no_grad():
            vs, vm = snn(va_x_snn)
            vp = score_spike_outputs(vs, vm, rate_logit_scale=5.0).numpy()
            vacc = float(np.mean(np.argmax(vp, axis=1) == va_y))
            vrep = classification_report(va_y, np.argmax(vp, axis=1), labels=[0, 1, 2], output_dict=True, zero_division=0)
            vf1 = float(vrep["macro avg"]["f1-score"])
            sc = 0.5 * vacc + 0.5 * vf1
        if sc >= best_s_score:
            best_s_score = sc
            best_s_state = {k: v.clone() for k, v in snn.state_dict().items()}
        print(f"[Distilled SNN] Epoch {ep:02d}/{epochs_snn} loss={tot_l/len(kd_loader):.4f} val_acc={vacc*100:.2f}% val_f1={vf1*100:.2f}%", flush=True)

    assert best_s_state is not None
    snn.load_state_dict(best_s_state)
    snn.eval()

    with torch.no_grad():
        vs, vm, va_lif1 = snn.forward_with_features(va_x_snn)
        va_snn_raw = vs.mean(dim=0) + 0.02 * torch.tanh(vm[-1])
        # Fit scalar rate logit scale on val
        best_scale = 5.0
        best_nll = 1e9
        for sc in np.linspace(1.5, 10.0, 35):
            nll = float(F.cross_entropy(va_snn_raw * float(sc), va_y_t).item())
            if nll < best_nll:
                best_nll = nll
                best_scale = float(round(sc, 3))
        va_snn_probs = F.softmax(va_snn_raw * best_scale, dim=1).numpy()

        ts, tm, te_lif1 = snn.forward_with_features(te_x_snn)
        te_snn_probs = score_spike_outputs(ts, tm, rate_logit_scale=best_scale).numpy()

    snn_conf_thr, snn_marg_thr = _select_unknown_thresholds_on_val(va_snn_probs, va_y)
    distilled_snn_metrics = _compute_metrics_from_probs(te_snn_probs, te_y, PRIORITY_CLASS_NAMES, snn_conf_thr, snn_marg_thr)
    print(
        f"[Distilled SNN-only] scale={best_scale} test_acc={distilled_snn_metrics['accuracy']*100:.2f}% "
        f"alarm_rec={distilled_snn_metrics['alarm_recall']*100:.1f}% siren_rec={distilled_snn_metrics['siren_recall']*100:.1f}% "
        f"ECE={distilled_snn_metrics['ece']:.4f}",
        flush=True,
    )

    yamnet = YAMNetTorch(patch_hop_seconds=0.96)
    # ------------------------------------------------------------------
    # Model C: Calibrated Hybrid YAMNet + SNN (`event_hybrid_snn_yamnet`)
    # ------------------------------------------------------------------
    fusion = SpikingSemanticFusion(lif_hidden_dim=snn.lif_hidden, emb_dim=1024, group_dim=9, output_size=3, dropout=0.30)
    fusion.snn_rate_scale.fill_(best_scale)
    hybrid = HybridSnnYamnetClassifier(snn=snn, fusion=fusion)

    # Freeze Conv2d backbone cleanly in eval() and precompute (N, feat_dim, 15) temporal sequences for fast CPU training
    snn.eval()
    for p in snn.backbone.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        tr_seq_chunks = []
        for s0 in range(0, len(tr_x_snn), 128):
            xb = tr_x_snn[s0 : s0 + 128]
            f = snn.backbone(xb.view(xb.shape[0], 2, 64, xb.shape[2]))
            tr_seq_chunks.append(f.reshape(xb.shape[0], -1, f.shape[3]))
        tr_seq_t = torch.cat(tr_seq_chunks, dim=0)

    seq_loader = DataLoader(TensorDataset(tr_seq_t, tr_emb_t, tr_grp_t, tr_y_t), batch_size=batch_size, sampler=sampler)
    train_params = [
        {"params": list(fusion.parameters()), "lr": 1.0e-3, "weight_decay": 2e-3},
        {"params": [p for p in snn.parameters() if p.requires_grad], "lr": 2.5e-4, "weight_decay": 1e-3},
    ]
    opt_h = torch.optim.AdamW(train_params)
    sched_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=epochs_fusion)

    def _run_head_from_seq(seq_b: torch.Tensor, eb: torch.Tensor, gb: torch.Tensor):
        b, _, steps = seq_b.shape
        m1 = snn.lif1.init_leaky()
        m_out = snn.lif_out.init_leaky()
        s1_rec, spk_rec, mem_rec = [], [], []
        for t_step in range(steps):
            ff = seq_b[:, :, t_step]
            if snn.dropout > 0.0 and hybrid.training:
                ff = F.dropout(ff, p=snn.dropout, training=True)
            s1, m1 = snn.lif1(snn.fc_in(ff), m1)
            s1_rec.append(s1)
            if snn.dropout > 0.0 and hybrid.training:
                s1 = F.dropout(s1, p=snn.dropout, training=True)
            so, m_out = snn.lif_out(snn.fc_out(s1), m_out)
            spk_rec.append(so)
            mem_rec.append(m_out)
        spk_t = torch.stack(spk_rec)
        mem_t = torch.stack(mem_rec)
        lif1_r = torch.stack(s1_rec).mean(dim=0)
        snn_log = (spk_t.mean(dim=0) + 0.02 * torch.tanh(mem_t[-1])) * fusion.snn_rate_scale
        return fusion(snn_log, lif1_r, eb, gb)

    best_h_state, best_h_val_loss = None, 1e9
    for ep in range(1, epochs_fusion + 1):
        hybrid.train()
        snn.backbone.eval()
        tot_hl = 0.0
        for seq_b, eb, gb, yb in seq_loader:
            out = _run_head_from_seq(seq_b, eb, gb)
            loss_main = F.cross_entropy(out.fused_logits, yb, label_smoothing=0.03)
            loss_snn_aux = F.cross_entropy(out.snn_logits, yb, label_smoothing=0.03)
            loss = loss_main + 0.25 * loss_snn_aux
            opt_h.zero_grad()
            loss.backward()
            opt_h.step()
            tot_hl += float(loss.item())
        sched_h.step()

        hybrid.eval()
        with torch.no_grad():
            vout = hybrid.forward_from_inputs(va_x_snn, va_emb_t, va_grp_t)
            vloss = float(F.cross_entropy(vout.fused_logits, va_y_t).item())
        if vloss <= best_h_val_loss:
            best_h_val_loss = vloss
            best_h_state = {
                "snn": {k: v.clone() for k, v in snn.state_dict().items()},
                "fusion": {k: v.clone() for k, v in fusion.state_dict().items()},
            }
        if ep % 5 == 0 or ep == epochs_fusion:
            vacc_h = float(np.mean(np.argmax(vout.fused_logits.numpy(), axis=1) == va_y))
            print(f"[Hybrid Fusion] Epoch {ep:02d}/{epochs_fusion} loss={tot_hl/len(seq_loader):.4f} val_acc={vacc_h*100:.2f}% val_nll={vloss:.4f}", flush=True)

    assert best_h_state is not None
    snn.load_state_dict(best_h_state["snn"])
    fusion.load_state_dict(best_h_state["fusion"])
    hybrid.eval()
    for p in snn.backbone.parameters():
        p.requires_grad_(True)

    # Calibrate temperature scaling strictly on validation set!
    with torch.no_grad():
        val_out = hybrid.forward_from_inputs(va_x_snn, va_emb_t, va_grp_t)
        uncal_val_probs = F.softmax(val_out.fused_logits, dim=1).numpy()
        temp_h = fit_temperature_scaling(val_out.fused_logits, va_y_t)
        fusion.temperature.fill_(temp_h)
        val_cal_probs = F.softmax(val_out.fused_logits / temp_h, dim=1).numpy()

        test_out = hybrid.forward_from_inputs(te_x_snn, te_emb_t, te_grp_t)
        uncal_test_probs = F.softmax(test_out.fused_logits, dim=1).numpy()
        test_cal_probs = F.softmax(test_out.fused_logits / temp_h, dim=1).numpy()
        mean_alpha_snn = float(test_out.alpha_snn.mean().item())

    hyb_conf_thr, hyb_marg_thr = _select_unknown_thresholds_on_val(val_cal_probs, va_y)
    hybrid_metrics = _compute_metrics_from_probs(test_cal_probs, te_y, PRIORITY_CLASS_NAMES, hyb_conf_thr, hyb_marg_thr)
    hybrid_metrics["uncalibrated_test_ece"] = round(expected_calibration_error(uncal_test_probs, te_y), 4)
    hybrid_metrics["uncalibrated_val_ece"] = round(expected_calibration_error(uncal_val_probs, va_y), 4)
    hybrid_metrics["calibrated_val_ece"] = round(expected_calibration_error(val_cal_probs, va_y), 4)
    hybrid_metrics["temperature"] = temp_h
    hybrid_metrics["mean_snn_blend_weight"] = round(mean_alpha_snn, 4)

    # ------------------------------------------------------------------
    # Model 0 (Baseline comparison): Old `event_snn_priority` on identical test split
    # ------------------------------------------------------------------
    old_meta = json.loads((EVENT_PRIORITY_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    old_stats = NormalizationStats.from_dict(old_meta["normalization"])
    old_mc = old_meta["model_config"]
    old_snn = SpikingSpectroTemporalSNN(
        n_mels=int(old_mc["n_mels"]),
        base_channels=int(old_mc["base_channels"]),
        output_size=int(old_mc["output_size"]),
        beta=float(old_mc["beta"]),
    )
    old_snn.load_state_dict(torch.load(EVENT_PRIORITY_MODEL_DIR / "weights.pt", map_location="cpu", weights_only=True))
    old_snn.eval()
    # Baseline model used raw pre-AGC waveforms!
    te_raw_feats = [
        extract_log_mel_delta_features(w, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        for w in te_wavs
    ]
    te_old_x = _z_score_feats(te_raw_feats, old_stats)
    old_dt = old_meta.get("decision_thresholds") or {}
    with torch.no_grad():
        os, om = old_snn(te_old_x)
        te_old_probs = score_spike_outputs(os, om, rate_logit_scale=float(old_dt.get("rate_logit_scale", 4.0))).numpy()
    old_metrics = _compute_metrics_from_probs(
        te_old_probs,
        te_y,
        PRIORITY_CLASS_NAMES,
        float(old_dt.get("unknown_confidence_threshold", 0.35)),
        float(old_dt.get("unknown_margin_threshold", 0.06)),
    )

    # ------------------------------------------------------------------
    # CPU single-window latency measurements (warm, realistic 2s clip path)
    # ------------------------------------------------------------------
    probe_wav = te_wavs[0]

    def _run_old_once():
        w = prepare_audio_window(probe_wav, SAMPLE_RATE, SAMPLE_RATE, TARGET_SAMPLES)
        f = extract_log_mel_delta_features(w, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        z = torch.from_numpy(np.clip((f - old_stats.mean) / old_stats.std, -8.0, 8.0)[None, :, :]).float()
        with torch.no_grad():
            old_snn(z)

    def _run_ym_once():
        w = normalize_active_waveform_rms(probe_wav, ** {k: v for k, v in agc_cfg.items() if k != "enabled"})
        out = yamnet.predict_waveform(w)
        gf = torch.from_numpy(extract_yamnet_group_features(out.mean_scores, out.max_scores)[None, :])
        em = torch.from_numpy(out.mean_embedding[None, :])
        with torch.no_grad():
            probe.calibrated_probs(em, gf)

    def _run_hybrid_once():
        w = normalize_active_waveform_rms(probe_wav, **{k: v for k, v in agc_cfg.items() if k != "enabled"})
        f = extract_log_mel_delta_features(w, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
        z = torch.from_numpy(np.clip((f - norm_stats.mean) / norm_stats.std, -8.0, 8.0)[None, :, :]).float()
        out = yamnet.predict_waveform(w)
        gf = torch.from_numpy(extract_yamnet_group_features(out.mean_scores, out.max_scores)[None, :])
        em = torch.from_numpy(out.mean_embedding[None, :])
        with torch.no_grad():
            hybrid.forward_from_inputs(z, em, gf)

    # Restore single-thread affinity strictly for single-clip CPU latency benchmark of YAMNet vs Hybrid
    torch.set_num_threads(1)
    lat_old = _measure_single_clip_latency(_run_old_once)
    lat_ym = _measure_single_clip_latency(_run_ym_once)
    lat_hyb = _measure_single_clip_latency(_run_hybrid_once)
    torch.set_num_threads(orig_threads)

    # ------------------------------------------------------------------
    # Real Pico ambient false-alert verification (stored COM13 WAV files)
    # ------------------------------------------------------------------
    pico_checks = {}
    for label_name, relp in [
        ("pico_quiet_com13", "outputs/diagnostics/live_com13_post_fix/raw_4ch_interleaved.wav"),
        ("pico_ambient_room_com13", "outputs/diagnostics/20261218_123843/raw_4ch_interleaved.wav"),
    ]:
        p_path = PROJECT_ROOT / relp
        if p_path.is_file():
            sig4, sr4 = sf.read(str(p_path), dtype="float32")
            w_mono = sig4.mean(axis=1) if sig4.ndim == 2 else sig4
            # Check non-overlapping 2s windows
            win_preds = []
            for s0 in range(0, max(1, len(w_mono) - TARGET_SAMPLES + 1), TARGET_SAMPLES):
                seg = w_mono[s0 : s0 + TARGET_SAMPLES]
                rms_raw = compute_rms_dbfs(seg)
                w_agc = normalize_active_waveform_rms(seg, **{k: v for k, v in agc_cfg.items() if k != "enabled"})
                f = extract_log_mel_delta_features(w_agc, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
                z = torch.from_numpy(np.clip((f - norm_stats.mean) / norm_stats.std, -8.0, 8.0)[None, :, :]).float()
                ym_out = yamnet.predict_waveform(w_agc)
                gf = torch.from_numpy(extract_yamnet_group_features(ym_out.mean_scores, ym_out.max_scores)[None, :])
                em = torch.from_numpy(ym_out.mean_embedding[None, :])
                with torch.no_grad():
                    hout = hybrid.forward_from_inputs(z, em, gf)
                    hp = hout.calibrated_probs[0].numpy()
                top_i = int(np.argmax(hp))
                win_preds.append({
                    "rms_dbfs": round(rms_raw, 2),
                    "yamnet_top": ym_out.top_class_name,
                    "hybrid_pred": PRIORITY_CLASS_NAMES[top_i],
                    "hybrid_score": round(float(hp[top_i]), 4),
                })
            pico_checks[label_name] = win_preds

    # Save Distilled SNN-only checkpoint (`event_snn_v4_distilled`)
    distilled_snn_dir.mkdir(parents=True, exist_ok=True)
    # Note: save pre-joint-tuning pure SNN weights as best_s_state!
    snn_pure = SpikingSpectroTemporalSNN(n_mels=64, base_channels=32, output_size=3, beta=0.85, dropout=0.22)
    snn_pure.load_state_dict(best_s_state)
    torch.save(snn_pure.state_dict(), distilled_snn_dir / "weights.pt")
    distilled_meta = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "priority",
        "is_genuine_snn": True,
        "class_names": PRIORITY_CLASS_NAMES,
        "preprocessing": {
            "feature_type": "log_mel_delta",
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mels": 64,
            "n_fft": N_FFT,
            "hop_length": 512,
            "target_frames": 62,
            "in_channels": 128,
            "agc": agc_cfg,
        },
        "normalization": norm_stats.to_dict(),
        "model_config": {"architecture": "SpikingSpectroTemporalSNN", "n_mels": 64, "base_channels": 32, "output_size": 3, "beta": 0.85},
        "decision_thresholds": {
            "rate_logit_scale": best_scale,
            "unknown_confidence_threshold": snn_conf_thr,
            "unknown_margin_threshold": snn_marg_thr,
            "scores_calibrated": False,
        },
        "evaluation": {"test": distilled_snn_metrics},
    }
    (distilled_snn_dir / "metadata.json").write_text(json.dumps(distilled_meta, indent=2), encoding="utf-8")

    # Save Calibrated Hybrid checkpoint (`event_hybrid_snn_yamnet`)
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    torch.save(snn.state_dict(), hybrid_dir / "snn_weights.pt")
    torch.save(fusion.state_dict(), hybrid_dir / "fusion_weights.pt")
    hybrid_meta = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "priority",
        "is_genuine_snn": True,
        "architecture": "HybridSnnYamnetClassifier",
        "class_names": PRIORITY_CLASS_NAMES,
        "preprocessing": {
            "feature_type": "hybrid_log_mel_delta_plus_yamnet",
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mels": 64,
            "n_fft": N_FFT,
            "hop_length": 512,
            "target_frames": 62,
            "in_channels": 128,
            "yamnet_patch_hop_seconds": 0.96,
            "yamnet_weights": "models/pretrained/yamnet/yamnet.h5",
            "agc": agc_cfg,
        },
        "normalization": norm_stats.to_dict(),
        "model_config": {
            "architecture": "HybridSnnYamnetClassifier",
            "snn": {"architecture": "SpikingSpectroTemporalSNN", "n_mels": 64, "base_channels": 32, "output_size": 3, "beta": 0.85},
            "fusion": {"lif_hidden_dim": snn.lif_hidden, "emb_dim": 1024, "group_dim": 9, "output_size": 3, "min_snn_weight": 0.25, "max_snn_weight": 0.80},
        },
        "decision_thresholds": {
            "temperature": temp_h,
            "snn_rate_scale": best_scale,
            "unknown_confidence_threshold": hyb_conf_thr,
            "unknown_margin_threshold": hyb_marg_thr,
            "scores_calibrated": True,
            "calibration_method": "val_temperature_scaling",
        },
        "evaluation": {"test": hybrid_metrics},
        "limitations": [
            "Single-label per 2s window; overlapping alarm+siren reports highest calibrated class probability as primary.",
            "Validation temperature calibration was fitted on source-held-out public dataset clips; real-room reverberation can still lower confidence.",
        ],
    }
    (hybrid_dir / "metadata.json").write_text(json.dumps(hybrid_meta, indent=2), encoding="utf-8")

    comparison = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_splits": {
            "train_clean_clips": len(train_rows),
            "train_augmented_total": len(aug_wavs),
            "val_clips": len(val_rows),
            "test_clips": len(test_rows),
            "test_source_groups": len({compute_source_group_key(r) for r in test_rows}),
        },
        "models": {
            "1_baseline_snn_old": {**old_metrics, "latency_ms_cpu": lat_old},
            "2_distilled_augmented_snn": {**distilled_snn_metrics, "latency_ms_cpu": lat_old},
            "3_yamnet_only_reference": {**ym_metrics, "latency_ms_cpu": lat_ym},
            "4_hybrid_yamnet_plus_snn_calibrated": {**hybrid_metrics, "latency_ms_cpu": lat_hyb},
        },
        "pico_ambient_offline_check": pico_checks,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode1_hybrid_comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _plot_comparison_cms(
        {
            "Baseline SNN": old_metrics,
            "Distilled SNN": distilled_snn_metrics,
            "YAMNet Ref": ym_metrics,
            "Hybrid SNN+YAMNet": hybrid_metrics,
        },
        PRIORITY_CLASS_NAMES,
        GRAPHS_DIR / "mode1_hybrid_confusion_comparison.png",
    )
    print(
        f"[Hybrid SNN+YAMNet] T={temp_h:.3f} | test_acc={hybrid_metrics['accuracy']*100:.2f}% | "
        f"alarm_rec={hybrid_metrics['alarm_recall']*100:.1f}% | siren_rec={hybrid_metrics['siren_recall']*100:.1f}% | "
        f"BG_false_emerg={hybrid_metrics['raw_false_emergency_rate_bg']*100:.2f}% | ECE={hybrid_metrics['ece']:.4f} | "
        f"CPU_lat={lat_hyb:.1f}ms",
        flush=True,
    )
    return comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Distilled SNN & Calibrated Hybrid YAMNet+SNN Mode 1.")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--epochs-snn", type=int, default=12)
    p.add_argument("--epochs-fusion", type=int, default=20)
    args = p.parse_args()
    train_mode1_hybrid_suite(overwrite=args.overwrite, epochs_snn=args.epochs_snn, epochs_fusion=args.epochs_fusion)

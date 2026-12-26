"""Mode 2 v3: Genuine snnTorch SpikingMachineSNN training, ablation, hybrid baseline & LOMO CV.

Features:
  - Uses unified mode2_features.py (identical preprocessing for training and live inference).
  - Genuine snnTorch SpikingMachineSNN (2D spectro-temporal + 1D acoustic descriptor stem ->
    3-layer LIF spiking head with learnable beta, adaptive thresholds, and atan surrogate).
  - Homeostatic firing-rate regularization to eliminate dead/saturated neurons.
  - Consistent rate_logit_scale across training, validation, testing, and live inference.
  - Separate validation-only threshold & hybrid blend optimization for fan and pump.
  - Full 4-fold Leave-One-Machine-ID-Out (LOMO) cross-validation retraining the entire
    pipeline (norm stats + SNN + default baseline + threshold) per fold.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import pathlib
import random
import time
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from acoustic_snn.networks.spiking_cnn import SpikingMachineSNN
from acoustic_snn.preprocessing.mode2_features import (
    MODE2_DESC_CHANNELS,
    MODE2_HOP_LENGTH,
    MODE2_N_MELS,
    MODE2_TARGET_FRAMES,
    extract_mode2_features,
    extract_mode2_summary_vector,
    preprocess_mode2_waveform,
)
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    fit_normalization_stats,
    score_spike_outputs,
)
from acoustic_snn.utils.config import (
    MACHINERY_CLASS_NAMES,
    MODELS_DIR,
    N_FFT,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)

UNIFIED_MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "mode2_unified_manifest.csv"
MACHINERY_SNN_V3_DIR = MODELS_DIR / "machinery_snn_v3"
MACHINERY_BASE_V3_DIR = MODELS_DIR / "machinery_baseline_v3"
RATE_LOGIT_SCALE = 5.0


def _is_abn(cond: str) -> bool:
    return cond.strip().lower() in ("abnormal", "anomaly")


def _extract_cached_dataset(
    rows: list[dict],
    *,
    machine_type: str = "",
    feat_tag: str = "mode2_full_138",
    include_descriptors: bool = True,
    per_clip_cmn: bool = False,
    target_rms_db: float | None = -24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess rows once with optional disk .npz cache for fast ablations & LOMO CV."""
    cache_dir = PROJECT_ROOT / "dataset" / "processed" / "mode2_feature_cache"
    cache_file = cache_dir / f"{machine_type}_{feat_tag}_{len(rows)}.npz" if machine_type else None
    if cache_file is not None and cache_file.is_file():
        print(f"  [cache hit] Loading {cache_file.name}...", flush=True)
        data = np.load(cache_file)
        return data["feats"], data["summs"], data["rms_vals"], data["ys"]

    feats, summs, rms_vals, ys = [], [], [], []
    t0 = time.perf_counter()
    for i, r in enumerate(rows):
        if i > 0 and i % 1600 == 0:
            print(f"  extracted {i}/{len(rows)} ({time.perf_counter() - t0:.1f}s)...", flush=True)
        sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"].strip()), dtype="float32", always_2d=False)
        proc, raw_rms = preprocess_mode2_waveform(
            sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES, highpass_hz=30.0, target_rms_db=target_rms_db
        )
        f = extract_mode2_features(
            proc,
            sample_rate=SAMPLE_RATE,
            n_mels=MODE2_N_MELS,
            n_fft=N_FFT,
            hop_length=MODE2_HOP_LENGTH,
            target_frames=MODE2_TARGET_FRAMES,
            include_descriptors=include_descriptors,
            per_clip_cmn=per_clip_cmn,
        )
        s = extract_mode2_summary_vector(proc, feat=f if include_descriptors else None, sample_rate=SAMPLE_RATE)
        feats.append(f)
        summs.append(s)
        rms_vals.append(raw_rms)
        ys.append(1 if _is_abn(r["condition"]) else 0)
    out_f = np.stack(feats, axis=0).astype(np.float32)
    out_s = np.stack(summs, axis=0).astype(np.float32)
    out_r = np.asarray(rms_vals, dtype=np.float32)
    out_y = np.asarray(ys, dtype=np.int64)
    print(f"  extracted {len(rows)}/{len(rows)} in {time.perf_counter() - t0:.1f}s", flush=True)
    if cache_file is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, feats=out_f, summs=out_s, rms_vals=out_r, ys=out_y)
    return out_f, out_s, out_r, out_y


class _TensorAugDataset(Dataset):
    def __init__(
        self,
        feats: np.ndarray,
        labels: np.ndarray,
        stats: NormalizationStats,
        *,
        n_mels: int = MODE2_N_MELS,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ):
        self.feats = feats
        self.labels = labels
        self.stats = stats
        self.n_mels = int(n_mels)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        f = self.feats[idx].copy()
        if self.augment:
            # Gain/distance jitter on Log-Mel bands
            if self.rng.random() < 0.70:
                f[: self.n_mels] += float(self.rng.uniform(-4.5, 4.5))
            # Microphone frequency-response tilt (laptop / INMP441 simulation)
            if self.rng.random() < 0.65:
                tilt = float(self.rng.uniform(-4.0, 4.0))
                slope = np.linspace(-tilt, tilt, self.n_mels, dtype=np.float32)[:, None]
                f[: self.n_mels] += slope
            # Mild random time shift
            if self.rng.random() < 0.50:
                sh = int(self.rng.integers(-10, 11))
                if sh != 0:
                    f = np.roll(f, sh, axis=1)
            # SpecAugment frequency mask
            if self.rng.random() < 0.40:
                bw = int(self.rng.integers(2, 7))
                f0 = int(self.rng.integers(0, self.n_mels - bw))
                f[f0 : f0 + bw, :] = self.stats.mean[f0 : f0 + bw]
            # SpecAugment time mask
            if self.rng.random() < 0.30:
                tw = int(self.rng.integers(2, 8))
                t0 = int(self.rng.integers(0, max(1, f.shape[1] - tw)))
                f[:, t0 : t0 + tw] = self.stats.mean
            # Subtle ambient sensor noise in dB feature space
            if self.rng.random() < 0.40:
                f[: self.n_mels] += self.rng.normal(0.0, 0.35, size=f[: self.n_mels].shape).astype(np.float32)

        z = np.clip((f - self.stats.mean) / self.stats.std, -8.0, 8.0).astype(np.float32)
        return torch.from_numpy(z), int(self.labels[idx])


def _extract_snn_outputs(
    net: SpikingMachineSNN,
    feats: np.ndarray,
    stats: NormalizationStats,
    batch_size: int = 128,
    rate_scale: float = RATE_LOGIT_SCALE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    net.eval()
    n = feats.shape[0]
    lats, p_abns, r1_all, r2_all, out_all = [], [], [], [], []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            fb = feats[start : start + batch_size]
            zb = np.clip((fb - stats.mean[None, :, :]) / stats.std[None, :, :], -8.0, 8.0).astype(np.float32)
            xb = torch.from_numpy(zb)
            so, mo, lat, diag = net.forward_with_diagnostics(xb)
            pr = score_spike_outputs(so, mo, rate_logit_scale=rate_scale)[:, 1].cpu().numpy()
            lats.append(lat.cpu().numpy().astype(np.float32))
            p_abns.append(pr.astype(np.float32))
            r1_all.append(diag["lif1_rates"].cpu().numpy())
            r2_all.append(diag["lif2_rates"].cpu().numpy())
            out_all.append(so.mean(dim=0).cpu().numpy())
    r1 = np.concatenate(r1_all, axis=0)
    r2 = np.concatenate(r2_all, axis=0)
    ro = np.concatenate(out_all, axis=0)
    spike_diag = {
        "lif1_mean_rate": round(float(r1.mean()), 4),
        "lif1_dead_neurons": int((r1.mean(axis=0) < 0.01).sum()),
        "lif1_total_neurons": int(r1.shape[1]),
        "lif1_saturated_neurons": int((r1.mean(axis=0) > 0.85).sum()),
        "lif2_mean_rate": round(float(r2.mean()), 4),
        "lif2_dead_neurons": int((r2.mean(axis=0) < 0.01).sum()),
        "lif2_total_neurons": int(r2.shape[1]),
        "out_normal_mean_rate": round(float(ro[:, 0].mean()), 4),
        "out_abnormal_mean_rate": round(float(ro[:, 1].mean()), 4),
    }
    return np.concatenate(lats, axis=0), np.concatenate(p_abns, axis=0), spike_diag


def _compute_metrics(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict:
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tp = int(((preds == 1) & (y_true == 1)).sum())
    has_both = len(np.unique(y_true)) == 2
    auc = float(roc_auc_score(y_true, scores)) if has_both else 0.0
    pauc = float(roc_auc_score(y_true, scores, max_fpr=0.1)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, scores)) if has_both else 0.0
    return {
        "n_clips": int(len(y_true)),
        "n_normal": int((y_true == 0).sum()),
        "n_abnormal": int((y_true == 1).sum()),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "precision_abnormal": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall_abnormal": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "recall_normal": round(float(tn / max(tn + fp, 1)), 4),
        "f1_abnormal": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "pauc_max_fpr_0_1": round(pauc, 4),
        "false_alarm_rate_normal": round(fp / max(fp + tn, 1), 4),
        "miss_rate_abnormal": round(fn / max(fn + tp, 1), 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _fit_fast_baseline(lat_norm: np.ndarray, summ_norm: np.ndarray, rms_norm: np.ndarray) -> dict:
    """Fit LedoitWolf Mahalanobis + SNN-latent + cosine prototype normal baseline."""
    mu_snn = lat_norm.mean(axis=0).astype(np.float32)
    std_snn = np.maximum(lat_norm.std(axis=0), 0.08).astype(np.float32)
    mu_spec = summ_norm.mean(axis=0).astype(np.float32)
    std_spec = np.maximum(summ_norm.std(axis=0), 0.35).astype(np.float32)

    # Fit LedoitWolf precision matrix on compressed 32-dim spectral summary + descriptor stats
    def _compress(s: np.ndarray) -> np.ndarray:
        mel_p = s[:56].reshape(28, 2).mean(axis=1)
        tail = s[64:] if s.shape[0] > 64 else np.zeros(20, dtype=np.float32)
        return np.concatenate([mel_p, tail], axis=0).astype(np.float32)

    c_arr = np.stack([_compress(x) for x in summ_norm], axis=0)
    mu_c = None
    prec_c = None
    if len(summ_norm) >= 10:
        try:
            lw = LedoitWolf(assume_centered=False).fit(c_arr)
            mu_c = lw.location_.astype(np.float32)
            prec_c = lw.get_precision().astype(np.float32)
        except Exception:
            mu_c = None
            prec_c = None

    def _raw_dist_batch(lats: np.ndarray, summs: np.ndarray) -> np.ndarray:
        d_snn = np.sqrt(np.mean(((lats - mu_snn[None, :]) / std_snn[None, :]) ** 2, axis=1))
        d_spec = np.sqrt(np.mean(((summs - mu_spec[None, :]) / std_spec[None, :]) ** 2, axis=1))
        num = np.sum(lats * mu_snn[None, :], axis=1)
        den = (np.linalg.norm(lats, axis=1) * float(np.linalg.norm(mu_snn))) + 1e-8
        d_cos = np.maximum(0.0, 1.0 - num / den)
        if prec_c is not None and mu_c is not None:
            cs = np.stack([_compress(x) for x in summs], axis=0) - mu_c[None, :]
            maha = np.sqrt(np.maximum(0.0, np.sum((cs @ prec_c) * cs, axis=1)) / float(cs.shape[1]))
            d_spec_term = 0.60 * maha + 0.40 * d_spec
        else:
            d_spec_term = d_spec
        return (0.45 * d_snn + 0.40 * d_spec_term + 0.15 * (6.0 * d_cos)).astype(np.float32)

    dists = _raw_dist_batch(lat_norm, summ_norm)
    d_mean = float(np.mean(dists))
    d_std = max(float(np.std(dists)), 0.12)
    # Tighter, realistic threshold (92nd percentile of normal, NOT p95 + 0.25 + inflated sigma!)
    d_thr = float(np.percentile(dists, 92))
    ood_max = float(max(np.percentile(dists, 99) * 2.8, d_mean + 6.5 * d_std))
    return {
        "mu_snn": mu_snn,
        "std_snn": std_snn,
        "mu_spec": mu_spec,
        "std_spec": std_spec,
        "mu_c": mu_c,
        "prec_c": prec_c,
        "dist_mean": d_mean,
        "dist_std": d_std,
        "dist_threshold": d_thr,
        "ood_max_distance": ood_max,
        "normal_rms_p10": float(np.percentile(rms_norm, 10)),
        "normal_rms_median": float(np.median(rms_norm)),
        "num_calibration_clips": int(len(rms_norm)),
        "scorer": _raw_dist_batch,
    }


def _baseline_scores(base: dict, lats: np.ndarray, summs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dists = base["scorer"](lats, summs)
    z = (dists - base["dist_threshold"]) / max(base["dist_std"] * 1.1, 0.18)
    probs = (1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0)))).astype(np.float32)
    return dists, probs


def _tune_threshold_val(y_val: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Tune binary threshold strictly on validation split balancing accuracy, recall, and FAR."""
    best_thr, best_obj = 0.50, -1e9
    for thr in np.linspace(0.20, 0.80, 61):
        preds = (scores >= thr).astype(np.int64)
        ba = float(balanced_accuracy_score(y_val, preds))
        rec_abn = float(recall_score(y_val, preds, zero_division=0))
        far = float(((preds == 1) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1))
        # Favor balanced accuracy & abnormal recall while keeping FAR controlled
        obj = 0.55 * ba + 0.45 * rec_abn - 0.55 * max(0.0, far - 0.08)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(round(thr, 3))
    return best_thr, round(best_obj, 4)


def _train_one_spiking_model(
    tr_feats: np.ndarray,
    tr_y: np.ndarray,
    va_feats: np.ndarray,
    va_y: np.ndarray,
    *,
    n_desc: int = MODE2_DESC_CHANNELS,
    epochs: int = 32,
    batch_size: int = 128,
    lr: float = 1.6e-3,
    base_channels: int = 24,
    lif_hidden: int = 96,
    threshold: float = 0.35,
    surrogate_name: str = "atan",
    seed: int = RANDOM_SEED,
    patience: int = 8,
) -> tuple[SpikingMachineSNN, NormalizationStats, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Fit normalization strictly on training split
    stats = fit_normalization_stats([tr_feats[i] for i in range(tr_feats.shape[0])])
    tr_ds = _TensorAugDataset(tr_feats, tr_y, stats, augment=True, seed=seed)

    c0 = max(1, int((tr_y == 0).sum()))
    c1 = max(1, int((tr_y == 1).sum()))
    w_arr = np.where(tr_y == 1, (c0 + c1) / (2.0 * c1), (c0 + c1) / (2.0 * c0))
    sampler = WeightedRandomSampler(w_arr.tolist(), num_samples=len(tr_ds), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler)

    net = SpikingMachineSNN(
        n_mels=MODE2_N_MELS,
        n_desc=n_desc,
        base_channels=base_channels,
        lif_hidden=lif_hidden,
        output_size=2,
        beta=0.80,
        threshold=threshold,
        dropout=0.22,
        surrogate_name=surrogate_name,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)

    best_auc, best_ep, best_state = -1.0, 0, None
    no_imp = 0
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        ep_loss = 0.0
        n_b = 0
        net.train()
        for xb, yb in tr_loader:
            so, mo, _, diag = net.forward_with_diagnostics(xb)
            logits = (so.mean(dim=0) + 0.05 * torch.tanh(mo[-1])) * RATE_LOGIT_SCALE
            ce = F.cross_entropy(logits, yb, label_smoothing=0.02)
            # Homeostatic spike-rate regularization prevents dead/saturated LIF neurons
            r1 = diag["lif1_rates"].mean(dim=0)
            r2 = diag["lif2_rates"].mean(dim=0)
            reg_rate = (
                F.relu(0.06 - r1).mean()
                + F.relu(r1 - 0.65).mean()
                + F.relu(0.06 - r2).mean()
                + F.relu(r2 - 0.65).mean()
            )
            loss = ce + 0.15 * reg_rate
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        _, vp_abn, vdiag = _extract_snn_outputs(net, va_feats, stats, rate_scale=RATE_LOGIT_SCALE)
        v_auc = float(roc_auc_score(va_y, vp_abn)) if len(np.unique(va_y)) == 2 else 0.5
        print(
            f"  ep {ep:02d}/{epochs} | loss={ep_loss/max(n_b,1):.4f} | val_auc={v_auc:.4f} | "
            f"r1={vdiag['lif1_mean_rate']:.3f} dead={vdiag['lif1_dead_neurons']}/{vdiag['lif1_total_neurons']} "
            f"out=({vdiag['out_normal_mean_rate']:.2f},{vdiag['out_abnormal_mean_rate']:.2f}) | "
            f"{time.perf_counter()-t_ep:.1f}s",
            flush=True,
        )
        if v_auc > best_auc + 1e-4:
            best_auc = v_auc
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience and ep >= 8:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, stats, {"best_epoch": best_ep, "best_val_roc_auc": round(best_auc, 4)}


def _benchmark_latency_ms(net: SpikingMachineSNN, feat_sample: np.ndarray, stats: NormalizationStats, n_runs: int = 20) -> float:
    zb = np.clip((feat_sample[None, :, :] - stats.mean[None, :, :]) / stats.std[None, :, :], -8.0, 8.0).astype(np.float32)
    xb = torch.from_numpy(zb)
    with torch.no_grad():
        for _ in range(3):
            net(xb)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            net(xb)
        return round(((time.perf_counter() - t0) * 1000.0) / n_runs, 2)


def _save_baseline_json(
    out_root: pathlib.Path,
    machine_type: str,
    base: dict,
    hyb_alpha: float,
    hyb_thr: float,
    label: str,
    feature_type: str,
    per_clip_cmn: bool,
) -> pathlib.Path:
    out_dir = out_root / machine_type
    out_dir.mkdir(parents=True, exist_ok=True)
    d = {
        "machine_type": machine_type,
        "machine_label": label,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_arch": "SpikingMachineSNN",
        "feature_type": feature_type,
        "per_clip_cmn": per_clip_cmn,
        "num_calibration_clips": base["num_calibration_clips"],
        "normal_rms_p10": round(base["normal_rms_p10"], 3),
        "normal_rms_median": round(base["normal_rms_median"], 3),
        "dist_mean": round(base["dist_mean"], 5),
        "dist_std": round(base["dist_std"], 5),
        "dist_threshold": round(base["dist_threshold"], 5),
        "ood_max_distance": round(base["ood_max_distance"], 5),
        "supervised_blend": round(1.0 - hyb_alpha, 4),
        "decision_threshold": round(hyb_thr, 4),
        "mu_snn": np.round(base["mu_snn"], 6).tolist(),
        "std_snn": np.round(base["std_snn"], 6).tolist(),
        "mu_spec": np.round(base["mu_spec"], 6).tolist(),
        "std_spec": np.round(base["std_spec"], 6).tolist(),
    }
    if base["mu_c"] is not None and base["prec_c"] is not None:
        d["mu_c"] = np.round(base["mu_c"], 6).tolist()
        d["prec_c"] = np.round(base["prec_c"], 6).tolist()
    p = out_dir / "baseline.json"
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return p


def run_mode2_v3(
    machines: tuple[str, ...] = ("fan", "pump"),
    manifest_path: pathlib.Path = UNIFIED_MANIFEST,
    epochs: int = 16,
    lomo_epochs: int = 12,
    include_descriptors: bool = True,
    per_clip_cmn: bool = False,
    seed: int = RANDOM_SEED,
    run_lomo: bool = True,
    overwrite: bool = False,
) -> dict:
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        all_rows = [r for r in csv.DictReader(fh) if r.get("status") == "saved"]

    feat_tag = (
        ("mode2_full_138" if include_descriptors else "log_mel_delta_128")
        + ("_cmn" if per_clip_cmn else "")
    )
    n_desc = MODE2_DESC_CHANNELS if include_descriptors else 0
    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "feature_type": feat_tag,
        "architecture": "SpikingMachineSNN",
        "is_genuine_snn": True,
        "rate_logit_scale": RATE_LOGIT_SCALE,
        "machines": {},
    }

    for m in machines:
        t_m0 = time.perf_counter()
        out_snn_dir = MACHINERY_SNN_V3_DIR / m
        if (out_snn_dir / "weights.pt").exists() and not overwrite:
            raise FileExistsError(f"v3 checkpoint already exists at {out_snn_dir}. Pass --overwrite.")

        m_rows = [r for r in all_rows if r["machine_type"] == m]
        print(f"\n[{m}] Loading/extracting cached features for {len(m_rows)} clips...", flush=True)
        # Load base un-centered cache to avoid redundant STFT, then apply CMN in-memory if requested
        feats_all, summs_all, rms_all, y_all = _extract_cached_dataset(
            m_rows,
            machine_type=m,
            feat_tag="mode2_full_138" if include_descriptors else "log_mel_delta_128",
            include_descriptors=include_descriptors,
            per_clip_cmn=False,
        )
        if per_clip_cmn:
            feats_all = feats_all.copy()
            feats_all[:, :MODE2_N_MELS, :] -= feats_all[:, :MODE2_N_MELS, :].mean(axis=(1, 2), keepdims=True)
        idx_map = list(range(len(m_rows)))

        # ── Split 1: Recording-held-out split across all physical machines ──
        by_src = defaultdict(list)
        for i, r in enumerate(m_rows):
            by_src[r["source_group"]].append(i)

        rng = random.Random(seed)
        tr_idx = [i for i, r in enumerate(m_rows) if r["dcase_split"] == "train"]
        va_idx, te_idx = [], []
        mids = sorted({r["machine_id"] for r in m_rows})
        for mid in mids:
            for cond in ("normal", "abnormal"):
                sgs = sorted([
                    sg for sg, idxs in by_src.items()
                    if m_rows[idxs[0]]["dcase_split"] == "test"
                    and m_rows[idxs[0]]["machine_id"] == mid
                    and m_rows[idxs[0]]["condition"] == cond
                ])
                rng.shuffle(sgs)
                nv = max(2, int(round(0.15 * len(sgs))))
                nt = max(2, int(round(0.15 * len(sgs))))
                for sg in sgs[:nv]:
                    va_idx.extend(by_src[sg])
                for sg in sgs[nv : nv + nt]:
                    te_idx.extend(by_src[sg])
                for sg in sgs[nv + nt :]:
                    tr_idx.extend(by_src[sg])

        # Use ALL training normal + abnormal clips with WeightedRandomSampler (validated winning ablation)
        tr_norm = [i for i in tr_idx if y_all[i] == 0]
        tr_abn = [i for i in tr_idx if y_all[i] == 1]
        rng.shuffle(tr_norm)
        tr_snn = tr_norm + tr_abn

        print(f"[{m}] Training SpikingMachineSNN (train={len(tr_snn)}, val={len(va_idx)}, test={len(te_idx)})...", flush=True)
        net, stats, tr_info = _train_one_spiking_model(
            feats_all[tr_snn], y_all[tr_snn], feats_all[va_idx], y_all[va_idx],
            n_desc=n_desc, epochs=epochs, seed=seed,
        )
        lat_tr_norm, _, _ = _extract_snn_outputs(net, feats_all[tr_norm[:800]], stats)
        lat_va, p_va, _ = _extract_snn_outputs(net, feats_all[va_idx], stats)
        lat_te, p_te, spike_diag = _extract_snn_outputs(net, feats_all[te_idx], stats)

        base = _fit_fast_baseline(lat_tr_norm, summs_all[tr_norm[:800]], rms_all[tr_norm[:800]])
        _, b_va = _baseline_scores(base, lat_va, summs_all[va_idx])
        _, b_te = _baseline_scores(base, lat_te, summs_all[te_idx])

        # Tune thresholds & blend strictly on validation split
        sup_thr, _ = _tune_threshold_val(y_all[va_idx], p_va)
        base_thr, _ = _tune_threshold_val(y_all[va_idx], b_va)

        best_al, best_hthr, best_hobj = 0.25, 0.50, -1e9
        for al in (0.0, 0.15, 0.25, 0.35, 0.50, 0.65):
            h_va = al * b_va + (1.0 - al) * p_va
            thr_c, obj_c = _tune_threshold_val(y_all[va_idx], h_va)
            if obj_c > best_hobj:
                best_hobj = obj_c
                best_al = float(al)
                best_hthr = thr_c

        h_te = best_al * b_te + (1.0 - best_al) * p_te
        sess_res = {
            "supervised_snn": _compute_metrics(y_all[te_idx], p_te, (p_te >= sup_thr).astype(np.int64)),
            "baseline_unsupervised": _compute_metrics(y_all[te_idx], b_te, (b_te >= base_thr).astype(np.int64)),
            "hybrid_calibrated": _compute_metrics(y_all[te_idx], h_te, (h_te >= best_hthr).astype(np.int64)),
            "tuned_thresholds": {
                "supervised_snn_thr": sup_thr,
                "baseline_thr": base_thr,
                "hybrid_baseline_weight": best_al,
                "hybrid_snn_weight": round(1.0 - best_al, 4),
                "hybrid_thr": best_hthr,
            },
        }
        latency_ms = _benchmark_latency_ms(net, feats_all[te_idx[0]], stats)

        # Save v3 checkpoint & baseline
        out_snn_dir.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out_snn_dir / "weights.pt")
        base_saved = _save_baseline_json(
            MACHINERY_BASE_V3_DIR, m, base, best_al, best_hthr,
            f"{m} (Mode 2 v3 {feat_tag})", feat_tag, per_clip_cmn,
        )

        # ── Split 2: Full 4-fold Leave-One-Machine-ID-Out CV ──
        lomo_folds = {}
        if run_lomo:
            for held in mids:
                other = [mid for mid in mids if mid != held]
                val_mid = other[-1]
                tr_mids = set(other[:-1])
                f_tr = [i for i in idx_map if m_rows[i]["machine_id"] in tr_mids and m_rows[i]["dcase_split"] == "test"]
                f_tr_n = [i for i in idx_map if m_rows[i]["machine_id"] in tr_mids and m_rows[i]["dcase_split"] == "train"][:600]
                f_tr = f_tr + f_tr_n
                f_va = [i for i in idx_map if m_rows[i]["machine_id"] == val_mid and m_rows[i]["dcase_split"] == "test"]
                f_te = [i for i in idx_map if m_rows[i]["machine_id"] == held and m_rows[i]["dcase_split"] == "test"]
                f_cal_pool = [i for i in idx_map if m_rows[i]["machine_id"] == held and m_rows[i]["dcase_split"] == "train"]

                print(f"[{m}] LOMO fold held={held} (train={tr_mids}, val={val_mid}, test={len(f_te)})...", flush=True)
                f_net, f_stats, f_info = _train_one_spiking_model(
                    feats_all[f_tr], y_all[f_tr], feats_all[f_va], y_all[f_va],
                    n_desc=n_desc, epochs=lomo_epochs, seed=seed,
                )
                f_tr_norm = [i for i in f_tr if y_all[i] == 0]
                fl_trn, _, _ = _extract_snn_outputs(f_net, feats_all[f_tr_norm[:500]], f_stats)
                fl_va, fp_va, _ = _extract_snn_outputs(f_net, feats_all[f_va], f_stats)
                fl_te, fp_te, _ = _extract_snn_outputs(f_net, feats_all[f_te], f_stats)

                f_base = _fit_fast_baseline(fl_trn, summs_all[f_tr_norm[:500]], rms_all[f_tr_norm[:500]])
                _, fb_va = _baseline_scores(f_base, fl_va, summs_all[f_va])
                _, fb_te = _baseline_scores(f_base, fl_te, summs_all[f_te])
                f_sup_thr, _ = _tune_threshold_val(y_all[f_va], fp_va)
                f_h_va = 0.25 * fb_va + 0.75 * fp_va
                f_h_thr, _ = _tune_threshold_val(y_all[f_va], f_h_va)
                f_h_te = 0.25 * fb_te + 0.75 * fp_te

                # Normal-only unit calibration using 30 clips (60s healthy audio) strictly from held-out machine's train normal
                cal30 = f_cal_pool[:30]
                fl_cal, _, _ = _extract_snn_outputs(f_net, feats_all[cal30], f_stats)
                f_base_c30 = _fit_fast_baseline(fl_cal, summs_all[cal30], rms_all[cal30])
                _, fbc30_te = _baseline_scores(f_base_c30, fl_te, summs_all[f_te])
                fc30_h_te = 0.55 * fbc30_te + 0.45 * fp_te

                lomo_folds[held] = {
                    "train_ids": sorted(tr_mids),
                    "val_id": val_mid,
                    "best_val_roc_auc": f_info["best_val_roc_auc"],
                    "zero_shot_supervised_snn": _compute_metrics(y_all[f_te], fp_te, (fp_te >= f_sup_thr).astype(np.int64)),
                    "zero_shot_hybrid": _compute_metrics(y_all[f_te], f_h_te, (f_h_te >= f_h_thr).astype(np.int64)),
                    "calibrated_60s_baseline": _compute_metrics(y_all[f_te], fbc30_te, (fbc30_te >= 0.50).astype(np.int64)),
                    "calibrated_60s_hybrid": _compute_metrics(y_all[f_te], fc30_h_te, (fc30_h_te >= 0.50).astype(np.int64)),
                }

        km = sess_res["hybrid_calibrated"]
        prof_stat = "validated" if (km["balanced_accuracy"] >= 0.85 and km["roc_auc"] >= 0.90) else "experimental"
        meta = {
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "machine",
            "machine_type": m,
            "profile_status": prof_stat,
            "is_genuine_snn": True,
            "class_names": MACHINERY_CLASS_NAMES,
            "threshold": sup_thr,
            "hybrid_threshold": best_hthr,
            "hybrid_baseline_weight": best_al,
            "preprocessing": {
                "feature_type": feat_tag,
                "include_descriptors": include_descriptors,
                "per_clip_cmn": per_clip_cmn,
                "highpass_hz": 30.0,
                "target_rms_db": -24.0,
                "sample_rate": SAMPLE_RATE,
                "clip_samples": TARGET_SAMPLES,
                "n_mels": MODE2_N_MELS,
                "n_desc": n_desc,
                "n_fft": N_FFT,
                "hop_length": MODE2_HOP_LENGTH,
                "target_frames": MODE2_TARGET_FRAMES,
                "in_channels": MODE2_N_MELS * 2 + n_desc,
            },
            "normalization": stats.to_dict(),
            "model_config": {
                "architecture": "SpikingMachineSNN",
                "n_mels": MODE2_N_MELS,
                "n_desc": n_desc,
                "base_channels": 24,
                "lif_hidden": 96,
                "output_size": 2,
                "beta": 0.80,
                "threshold": 0.35,
                "dropout": 0.22,
                "surrogate_name": "atan",
            },
            "decision_thresholds": {
                "rate_logit_scale": RATE_LOGIT_SCALE,
                "abnormal_score_threshold": sup_thr,
                "hybrid_threshold": best_hthr,
                "scores_calibrated": False,
            },
            "training_info": tr_info,
            "spike_diagnostics": spike_diag,
            "cpu_inference_latency_ms": latency_ms,
            "evaluation": {
                "session_held_out": sess_res,
                "leave_one_machine_out": lomo_folds,
            },
        }
        (out_snn_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        report["machines"][m] = {
            "elapsed_sec": round(time.perf_counter() - t_m0, 1),
            "profile_status": prof_stat,
            "snn_v3_dir": str(out_snn_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "baseline_v3_path": str(base_saved.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "cpu_inference_latency_ms": latency_ms,
            "spike_diagnostics": spike_diag,
            "training_info": tr_info,
            "session_held_out": sess_res,
            "leave_one_machine_out": lomo_folds,
        }
        sm = sess_res["supervised_snn"]
        print(
            f"[{m}] DONE ({report['machines'][m]['elapsed_sec']}s) | "
            f"SNN acc={sm['accuracy']*100:.2f}% rec={sm['recall_abnormal']*100:.2f}% F1={sm['f1_abnormal']:.4f} AUC={sm['roc_auc']:.4f} FAR={sm['false_alarm_rate_normal']*100:.2f}% | "
            f"Hyb acc={km['accuracy']*100:.2f}% rec={km['recall_abnormal']*100:.2f}% F1={km['f1_abnormal']:.4f} AUC={km['roc_auc']:.4f} FAR={km['false_alarm_rate_normal']*100:.2f}% | "
            f"dead={spike_diag['lif1_dead_neurons']}/{spike_diag['lif1_total_neurons']} lat={latency_ms}ms",
            flush=True,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_report = REPORTS_DIR / "mode2_v3_eval.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Mode 2 v3] Report written to {out_report}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train Mode 2 v3 SpikingMachineSNN + LOMO CV.")
    ap.add_argument("--machines", nargs="+", default=["fan", "pump"])
    ap.add_argument("--manifest", type=pathlib.Path, default=UNIFIED_MANIFEST)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lomo-epochs", type=int, default=12)
    ap.add_argument("--no-desc", action="store_true")
    ap.add_argument("--cmn", action="store_true")
    ap.add_argument("--skip-lomo", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_mode2_v3(
        machines=tuple(args.machines),
        manifest_path=args.manifest,
        epochs=args.epochs,
        lomo_epochs=args.lomo_epochs,
        include_descriptors=not args.no_desc,
        per_clip_cmn=args.cmn,
        run_lomo=not args.skip_lomo,
        overwrite=args.overwrite,
    )

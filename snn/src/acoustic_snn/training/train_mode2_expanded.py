"""Phase P1: Expanded DCASE Mode 2 training, LedoitWolf+SNN baseline comparison, and phone-playback eval."""

import argparse
from collections import defaultdict
import csv
import json
import pathlib
import random
import time
import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score, roc_auc_score
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from acoustic_snn.inference.machinery_baseline import (
    MachineryBaselineProfile,
    extract_machinery_batch,
    fit_normal_baseline,
)
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    extract_log_mel_delta_features,
    fit_normalization_stats,
    prepare_audio_window,
    score_spike_outputs,
)
from acoustic_snn.training.train_mode1_traffic import _apply_phone_mems_eq_reverb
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

EXPANDED_MACH_MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "machinery_expanded_manifest.csv"
MACHINERY_SNN_V2_DIR = MODELS_DIR / "machinery_snn_v2"
MACHINERY_BASE_V2_DIR = MODELS_DIR / "machinery_baseline_v2"


class _MachineryAugDataset(Dataset):
    def __init__(
        self,
        clips: list[np.ndarray],
        labels: np.ndarray,
        norm_stats: NormalizationStats | None = None,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ):
        self.clips = clips
        self.labels = labels
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.feats = [
            extract_log_mel_delta_features(c, SAMPLE_RATE, n_mels=64, n_fft=N_FFT, hop_length=512, target_frames=62)
            for c in clips
        ]
        self.norm_stats = norm_stats if norm_stats is not None else fit_normalization_stats(self.feats)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        feat = self.feats[idx].copy()
        if self.augment:
            # Apply playback gain/spectral tilt jitter + mild time roll + SpecAugment
            if self.rng.random() < 0.70:
                feat[:64] += float(self.rng.uniform(-10.0, 5.0))
            if self.rng.random() < 0.60:
                # Frequency-slope EQ simulation on Mel bins
                tilt = float(self.rng.uniform(-3.5, 3.5))
                slope = np.linspace(-tilt, tilt, 64, dtype=np.float32)[:, None]
                feat[:64] += slope
            if self.rng.random() < 0.50:
                sh = int(self.rng.integers(-8, 9))
                if sh != 0:
                    feat = np.roll(feat, sh, axis=1)
            if self.rng.random() < 0.35:
                f0 = int(self.rng.integers(0, 56))
                feat[f0 : f0 + 5, :] = self.norm_stats.mean[f0 : f0 + 5]
        z = np.clip((feat - self.norm_stats.mean) / self.norm_stats.std, -8.0, 8.0).astype(np.float32)
        return torch.from_numpy(z), int(self.labels[idx])


def _is_abnormal_cond(cond: str) -> bool:
    return cond.strip().lower() in ("abnormal", "anomaly")


def _load_wavs_from_rows(rows: list[dict]) -> tuple[list[np.ndarray], np.ndarray]:
    clips, ys = [], []
    for r in rows:
        sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"].strip()), dtype="float32", always_2d=False)
        clips.append(prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES))
        ys.append(1 if _is_abnormal_cond(r["condition"]) else 0)
    return clips, np.asarray(ys, dtype=np.int64)


def _train_supervised_snn(
    tr_clips: list[np.ndarray],
    tr_y: np.ndarray,
    va_clips: list[np.ndarray],
    va_y: np.ndarray,
    epochs: int = 10,
    batch_size: int = 128,
    seed: int = RANDOM_SEED,
) -> tuple[SpikingConvClassifier, NormalizationStats, float]:
    torch.manual_seed(seed)
    tr_ds = _MachineryAugDataset(tr_clips, tr_y, norm_stats=None, augment=True, seed=seed)
    stats = tr_ds.norm_stats
    va_ds = _MachineryAugDataset(va_clips, va_y, norm_stats=stats, augment=False, seed=seed)

    c0 = max(1, int((tr_y == 0).sum()))
    c1 = max(1, int((tr_y == 1).sum()))
    w_arr = np.where(tr_y == 1, (c0 + c1) / (2.0 * c1), (c0 + c1) / (2.0 * c0))
    sampler = WeightedRandomSampler(w_arr.tolist(), num_samples=len(tr_ds), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    net = SpikingConvClassifier(in_channels=128, hidden_channels=80, output_size=2, beta=0.85, dropout=0.22)
    opt = torch.optim.AdamW(net.parameters(), lr=1.4e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_auc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        net.train()
        for xb, yb in tr_loader:
            so, mo = net(xb)
            logits = (so.mean(dim=0) + 0.02 * torch.tanh(mo[-1])) * 5.0
            loss = F.cross_entropy(logits, yb, label_smoothing=0.03)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        net.eval()
        vp, vy = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                so, mo = net(xb)
                pr = score_spike_outputs(so, mo, rate_logit_scale=4.0)[:, 1].cpu().numpy()
                vp.append(pr); vy.append(yb.numpy())
        vp_a = np.concatenate(vp); vy_a = np.concatenate(vy)
        auc = float(roc_auc_score(vy_a, vp_a)) if len(np.unique(vy_a)) == 2 else 0.5
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval()
    return net, stats, round(best_auc, 4)


def _compute_binary_metrics(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> dict:
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tp = int(((preds == 1) & (y_true == 1)).sum())
    rep = classification_report(y_true, preds, labels=[0, 1], target_names=MACHINERY_CLASS_NAMES, output_dict=True, zero_division=0)
    auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else 0.0
    pauc = float(roc_auc_score(y_true, scores, max_fpr=0.1)) if len(np.unique(y_true)) == 2 else 0.0
    return {
        "n_clips": len(y_true),
        "n_normal": int((y_true == 0).sum()),
        "n_abnormal": int((y_true == 1).sum()),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
        "normal_precision": round(float(rep["normal"]["precision"]), 4),
        "normal_recall": round(float(rep["normal"]["recall"]), 4),
        "abnormal_precision": round(float(rep["abnormal"]["precision"]), 4),
        "abnormal_recall": round(float(rep["abnormal"]["recall"]), 4),
        "anomaly_f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "pauc_max_fpr_0_1": round(pauc, 4),
        "false_alarm_rate_normal": round(fp / max(fp + tn, 1), 4),
        "miss_rate_abnormal": round(fn / max(fn + tp, 1), 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _eval_methods(
    profile: MachineryBaselineProfile,
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    clips: list[np.ndarray],
    y_true: np.ndarray,
    sup_thr: float,
    hyb_alpha: float = 0.50,
) -> dict:
    lats, specs, p_abns, rms_vals = extract_machinery_batch(net, stats, clips, rate_scale=4.0)
    sup_preds = (p_abns >= sup_thr).astype(np.int64)

    base_scores, hyb_scores, base_preds, hyb_preds = [], [], [], []
    orig_blend = profile.supervised_blend
    try:
        profile.supervised_blend = 0.0
        for l, s, pa, r in zip(lats, specs, p_abns, rms_vals):
            b_res = profile.score_window(l, s, float(pa), float(r), uncertain_half_band=0.0)
            base_scores.append(b_res.anomaly_score)
            base_preds.append(1 if b_res.condition == "abnormal" else 0)
            h_sc = hyb_alpha * b_res.anomaly_score + (1.0 - hyb_alpha) * float(pa)
            hyb_scores.append(h_sc)
            hyb_preds.append(1 if h_sc >= 0.50 else 0)
    finally:
        profile.supervised_blend = orig_blend

    return {
        "supervised_snn": _compute_binary_metrics(y_true, p_abns, sup_preds),
        "baseline_unsupervised": _compute_binary_metrics(y_true, np.asarray(base_scores), np.asarray(base_preds)),
        "hybrid_calibrated": _compute_binary_metrics(y_true, np.asarray(hyb_scores), np.asarray(hyb_preds)),
    }


def _tune_sup_thr_and_blend(
    profile: MachineryBaselineProfile,
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    va_clips: list[np.ndarray],
    va_y: np.ndarray,
) -> tuple[float, float]:
    lats, specs, p_abns, rms_vals = extract_machinery_batch(net, stats, va_clips, rate_scale=4.0)
    best_thr, best_obj = 0.5, -1e9
    for thr in np.linspace(0.35, 0.78, 18):
        pr = (p_abns >= thr).astype(int)
        ba = float(balanced_accuracy_score(va_y, pr))
        far = float(((pr == 1) & (va_y == 0)).sum() / max((va_y == 0).sum(), 1))
        u = ba - 0.35 * max(0.0, far - 0.05)
        if u > best_obj:
            best_obj = u; best_thr = float(round(thr, 3))

    orig_b = profile.supervised_blend
    profile.supervised_blend = 0.0
    b_scores = np.asarray([
        profile.score_window(l, s, float(pa), float(r), uncertain_half_band=0.0).anomaly_score
        for l, s, pa, r in zip(lats, specs, p_abns, rms_vals)
    ])
    profile.supervised_blend = orig_b

    best_alpha, best_h_obj = 0.50, -1e9
    for al in (0.20, 0.35, 0.50, 0.65, 0.80):
        hsc = al * b_scores + (1.0 - al) * p_abns
        hpr = (hsc >= 0.50).astype(int)
        ba = float(balanced_accuracy_score(va_y, hpr))
        far = float(((hpr == 1) & (va_y == 0)).sum() / max((va_y == 0).sum(), 1))
        u = ba - 0.35 * max(0.0, far - 0.05)
        if u > best_h_obj:
            best_h_obj = u; best_alpha = float(al)
    return best_thr, best_alpha


def run_mode2_expanded(
    machines: tuple[str, ...] = ("fan", "pump"),
    epochs: int = 16,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    with open(EXPANDED_MACH_MANIFEST, newline="", encoding="utf-8") as fh:
        all_rows = [r for r in csv.DictReader(fh) if r.get("status") == "saved"]

    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machines": {}}
    rng_pb = np.random.default_rng(seed + 55)

    for m in machines:
        out_snn_dir = MACHINERY_SNN_V2_DIR / m
        if (out_snn_dir / "weights.pt").exists() and not overwrite:
            raise FileExistsError(f"Mode 2 v2 checkpoint exists at {out_snn_dir}. Pass --overwrite.")

        m_rows = [r for r in all_rows if r["machine_type"] == m]
        # Build recording-held-out session splits across all 4 machine IDs:
        #   - All dcase_split=='train' normal rows -> train
        #   - dcase_split=='test' rows grouped by source_file: 70% train / 15% val / 15% test
        by_src = defaultdict(list)
        for r in m_rows:
            by_src[r["source_file"]].append(r)

        rng = random.Random(seed)
        tr_rows = [r for r in m_rows if r["dcase_split"] == "train"]
        va_rows, te_rows = [], []
        for mid in sorted({r["machine_id"] for r in m_rows}):
            for cond_key in ("normal", "anomaly"):
                srcs = sorted([
                    s for s, rs in by_src.items()
                    if rs[0]["dcase_split"] == "test"
                    and rs[0]["machine_id"] == mid
                    and (("abnormal" if _is_abnormal_cond(rs[0]["condition"]) else "normal") == ("abnormal" if cond_key == "anomaly" else "normal"))
                ])
                rng.shuffle(srcs)
                nv = max(2, int(round(0.15 * len(srcs))))
                nt = max(2, int(round(0.15 * len(srcs))))
                for s in srcs[:nv]: va_rows.extend(by_src[s])
                for s in srcs[nv : nv + nt]: te_rows.extend(by_src[s])
                for s in srcs[nv + nt :]: tr_rows.extend(by_src[s])

        # Cap train normal slightly (~len(abn)+300 clips) for balanced SNN training while reserving full normal pool for baseline fit
        tr_norm_all = [r for r in tr_rows if not _is_abnormal_cond(r["condition"])]
        tr_abn_all = [r for r in tr_rows if _is_abnormal_cond(r["condition"])]
        rng.shuffle(tr_norm_all)
        tr_snn_rows = tr_norm_all[: min(len(tr_norm_all), len(tr_abn_all) + 300)] + tr_abn_all

        tr_c, tr_y = _load_wavs_from_rows(tr_snn_rows)
        va_c, va_y = _load_wavs_from_rows(va_rows)
        te_c, te_y = _load_wavs_from_rows(te_rows)
        te_pb_c = [_apply_phone_mems_eq_reverb(c, rng_pb, doppler_shift=False) for c in te_c]

        print(f"[Mode 2 {m}] Training SNN v2 (train={len(tr_c)} [norm={int((tr_y==0).sum())}, abn={int((tr_y==1).sum())}], val={len(va_c)}, test={len(te_c)})...", flush=True)
        net, stats, _ = _train_supervised_snn(tr_c, tr_y, va_c, va_y, epochs=epochs, seed=seed)

        # Fit normal-only LedoitWolf+SNN baseline on training normal pool
        norm_pool_c, _ = _load_wavs_from_rows(tr_norm_all[:600])
        base_prof = fit_normal_baseline(m, net, stats, norm_pool_c, rate_scale=4.0, k_sigma=2.4, supervised_blend=0.45, machine_label=f"{m} (DCASE expanded v2)")
        sup_thr, hyb_alpha = _tune_sup_thr_and_blend(base_prof, net, stats, va_c, va_y)
        base_prof.supervised_blend = round(1.0 - hyb_alpha, 4)

        known_sess_res = _eval_methods(base_prof, net, stats, te_c, te_y, sup_thr, hyb_alpha)
        playback_sess_res = _eval_methods(base_prof, net, stats, te_pb_c, te_y, sup_thr, hyb_alpha)

        # Leave-one-machine-ID-out: train on id_00, id_02; val on id_04; test strictly unseen id_06
        u_tr = [r for r in m_rows if r["machine_id"] in ("id_00", "id_02") and r["dcase_split"] == "test"] + [r for r in m_rows if r["machine_id"] in ("id_00", "id_02") and r["dcase_split"] == "train"][:400]
        u_va = [r for r in m_rows if r["machine_id"] == "id_04" and r["dcase_split"] == "test"]
        uc_tr, uy_tr = _load_wavs_from_rows(u_tr)
        uc_va, uy_va = _load_wavs_from_rows(u_va)
        net_u, stats_u, _ = _train_supervised_snn(uc_tr, uy_tr, uc_va, uy_va, epochs=epochs, seed=seed)

        u_norm_pool, _ = _load_wavs_from_rows([r for r in u_tr if not _is_abnormal_cond(r["condition"])][:450])
        prof_u_zero = fit_normal_baseline(m, net_u, stats_u, u_norm_pool, rate_scale=4.0, k_sigma=2.4, supervised_blend=0.50)
        u_sup_thr, u_hyb_al = _tune_sup_thr_and_blend(prof_u_zero, net_u, stats_u, uc_va, uy_va)

        # Hold out id_06 test split strictly for evaluation, and take calibration clips strictly from id_06 dcase 'train' normal!
        id06_cal_pool_rows = [r for r in m_rows if r["machine_id"] == "id_06" and not _is_abnormal_cond(r["condition"]) and r["dcase_split"] == "train"]
        id06_eval_rows = [r for r in m_rows if r["machine_id"] == "id_06" and r["dcase_split"] == "test"]
        id06_eval_c, id06_eval_y = _load_wavs_from_rows(id06_eval_rows)
        id06_pb_c = [_apply_phone_mems_eq_reverb(c, rng_pb, doppler_shift=False) for c in id06_eval_c]

        zero_shot_06 = _eval_methods(prof_u_zero, net_u, stats_u, id06_eval_c, id06_eval_y, u_sup_thr, u_hyb_al)

        cal30_c, _ = _load_wavs_from_rows(id06_cal_pool_rows[:35])
        prof_u_cal35 = fit_normal_baseline(m, net_u, stats_u, cal30_c, rate_scale=4.0, k_sigma=2.3, supervised_blend=0.20)
        cal35_06 = _eval_methods(prof_u_cal35, net_u, stats_u, id06_eval_c, id06_eval_y, u_sup_thr, hyb_alpha=0.80)
        cal35_06_pb = _eval_methods(prof_u_cal35, net_u, stats_u, id06_pb_c, id06_eval_y, u_sup_thr, hyb_alpha=0.80)

        # Save v2 SNN & baseline artifacts
        out_snn_dir.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), out_snn_dir / "weights.pt")
        km = known_sess_res["hybrid_calibrated"]
        um = cal35_06["hybrid_calibrated"]
        prof_stat = "validated" if (km["balanced_accuracy"] >= 0.85 and km["roc_auc"] >= 0.90) else "experimental"
        meta = {
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": "machine",
            "machine_type": m,
            "profile_status": prof_stat,
            "is_genuine_snn": True,
            "class_names": MACHINERY_CLASS_NAMES,
            "threshold": sup_thr,
            "preprocessing": {"feature_type": "log_mel_delta", "sample_rate": SAMPLE_RATE, "clip_samples": TARGET_SAMPLES, "n_mels": 64, "n_fft": N_FFT, "hop_length": 512, "target_frames": 62, "in_channels": 128},
            "normalization": stats.to_dict(),
            "model_config": {"architecture": "SpikingConvClassifier", "in_channels": 128, "hidden_channels": 80, "output_size": 2, "beta": 0.85},
            "decision_thresholds": {"rate_logit_scale": 4.0, "abnormal_score_threshold": sup_thr, "scores_calibrated": False},
            "evaluation": {"known_session_held_out": known_sess_res, "unseen_id06_calibrated": cal35_06},
        }
        (out_snn_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        base_saved = base_prof.save(MACHINERY_BASE_V2_DIR)

        report["machines"][m] = {
            "profile_status": prof_stat,
            "snn_v2_dir": str(out_snn_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "baseline_v2_path": str(base_saved.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "known_session_held_out": known_sess_res,
            "known_session_phone_sim": playback_sess_res,
            "unseen_id06_zero_shot": zero_shot_06,
            "unseen_id06_calibrated_35": cal35_06,
            "unseen_id06_calibrated_phone_sim": cal35_06_pb,
        }
        print(
            f"[Mode 2 {m}] KnownHyb(bal_acc={km['balanced_accuracy']*100:.1f}%, AUC={km['roc_auc']:.4f}, F1={km['anomaly_f1']:.3f}, FAR={km['false_alarm_rate_normal']*100:.1f}%) | "
            f"Unseen_id06_zeroAUC={zero_shot_06['hybrid_calibrated']['roc_auc']:.4f} -> Cal35(bal_acc={um['balanced_accuracy']*100:.1f}%, AUC={um['roc_auc']:.4f}, F1={um['anomaly_f1']:.3f}, FAR={um['false_alarm_rate_normal']*100:.1f}%)",
            flush=True,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode2_expanded_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train & evaluate Mode 2 expanded SNN + LedoitWolf Baseline.")
    ap.add_argument("--machines", nargs="+", default=["fan", "pump"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run_mode2_expanded(machines=tuple(args.machines), epochs=args.epochs, overwrite=args.overwrite)

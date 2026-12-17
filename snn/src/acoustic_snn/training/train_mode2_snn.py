"""Train and evaluate genuine SNN Mode 2 Machinery Condition models ('fan', 'pump').

Each supported machine type trains a dedicated SpikingConvClassifier (snnTorch LIF neurons)
on Log-Mel + delta-Log-Mel features to distinguish normal vs abnormal operating audio.
Evaluates both:
  1) Session-held-out recordings (grouped strictly by source_file across DCASE machine IDs)
  2) Leave-one-machine-ID-out cross-unit transfer (holding out physical machine id_06)
Marks weak cross-unit profiles honestly as 'experimental'.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import pathlib
import random
import time
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
import snntorch.functional as SF
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    extract_log_mel_delta_features,
    fit_normalization_stats,
    prepare_audio_window,
    score_spike_outputs,
)
from acoustic_snn.utils.config import (
    MACHINERY_CLASS_NAMES,
    MACHINERY_MANIFEST_PATH,
    MACHINERY_SNN_MODELS_DIR,
    N_FFT,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


class _MachinerySpikeDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        norm_stats: NormalizationStats | None = None,
        n_mels: int = 64,
        hop_length: int = 512,
        target_frames: int = 62,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ):
        self.rows = rows
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.target_frames = target_frames
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.feats: list[np.ndarray] = []
        self.labels: list[int] = []
        for r in rows:
            sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"]), dtype="float32", always_2d=False)
            clip = prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES)
            feat = extract_log_mel_delta_features(
                clip, SAMPLE_RATE, n_mels=n_mels, n_fft=N_FFT, hop_length=hop_length, target_frames=target_frames
            )
            self.feats.append(feat)
            self.labels.append(1 if r["condition"] == "abnormal" else 0)

        self.norm_stats = norm_stats if norm_stats is not None else fit_normalization_stats(self.feats)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        feat = self.feats[idx].copy()
        if self.augment and self.rng.random() < 0.6:
            feat[: self.n_mels] += float(self.rng.uniform(-7.0, 4.0))
        z = (feat - self.norm_stats.mean) / self.norm_stats.std
        return torch.from_numpy(np.clip(z, -8.0, 8.0).astype(np.float32)), self.labels[idx]


def _eval_machinery(model: SpikingConvClassifier, loader: DataLoader, rate_logit_scale: float = 4.0) -> dict:
    model.eval()
    abn_scores, y_true = [], []
    with torch.no_grad():
        for xb, yb in loader:
            spk_out, mem_out = model(xb)
            probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_logit_scale)
            abn_scores.extend(probs[:, 1].cpu().numpy().tolist())
            y_true.extend(yb.numpy().tolist())
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(abn_scores, dtype=float)
    auc = float(roc_auc_score(y_arr, s_arr)) if len(np.unique(y_arr)) > 1 else 0.5
    return {"y_true": y_arr, "abnormal_scores": s_arr, "roc_auc": auc}


def _fit_snn_pair(
    tr_rows: list[dict],
    va_rows: list[dict],
    te_rows: list[dict],
    *,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = RANDOM_SEED,
) -> tuple[SpikingConvClassifier, NormalizationStats, float, dict, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_ds = _MachinerySpikeDataset(tr_rows, augment=True, seed=seed)
    stats = tr_ds.norm_stats
    va_ds = _MachinerySpikeDataset(va_rows, norm_stats=stats, augment=False, seed=seed)
    te_ds = _MachinerySpikeDataset(te_rows, norm_stats=stats, augment=False, seed=seed)

    counts = Counter(tr_ds.labels)
    weights = [1.0 / max(counts[y], 1) for y in tr_ds.labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_ds), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, sampler=sampler)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)

    model = SpikingConvClassifier(in_channels=128, hidden_channels=80, output_size=2, beta=0.85, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = torch.nn.CrossEntropyLoss()

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            spk, mem = model(xb)
            logits = (spk.mean(dim=0) + 0.02 * torch.tanh(mem[-1])) * 6.0
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        ve = _eval_machinery(model, va_loader)
        if ve["roc_auc"] >= best_auc:
            best_auc = ve["roc_auc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    ve_final = _eval_machinery(model, va_loader)
    # Tune abnormal decision threshold strictly on validation split prioritizing low false alarms on normal
    best_thr, best_obj = 0.5, -1e9
    for thr in np.linspace(0.30, 0.75, 19):
        preds = (ve_final["abnormal_scores"] >= thr).astype(int)
        yt = ve_final["y_true"]
        tn = int(((preds == 0) & (yt == 0)).sum())
        fp = int(((preds == 1) & (yt == 0)).sum())
        fn = int(((preds == 0) & (yt == 1)).sum())
        tp = int(((preds == 1) & (yt == 1)).sum())
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        obj = tpr - 1.3 * fpr
        if obj > best_obj:
            best_obj = obj
            best_thr = float(round(thr, 3))

    te_final = _eval_machinery(model, te_loader)
    te_preds = (te_final["abnormal_scores"] >= best_thr).astype(int)
    yt = te_final["y_true"]
    tn = int(((te_preds == 0) & (yt == 0)).sum())
    fp = int(((te_preds == 1) & (yt == 0)).sum())
    fn = int(((te_preds == 0) & (yt == 1)).sum())
    tp = int(((te_preds == 1) & (yt == 1)).sum())
    metrics = {
        "val_roc_auc": round(ve_final["roc_auc"], 4),
        "test_roc_auc": round(te_final["roc_auc"], 4),
        "test_accuracy": round(float(np.mean(te_preds == yt)), 4),
        "false_alarm_rate_normal": round(fp / max(fp + tn, 1), 4),
        "miss_rate_abnormal": round(fn / max(fn + tp, 1), 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            yt, te_preds, labels=[0, 1], target_names=MACHINERY_CLASS_NAMES, output_dict=True, zero_division=0
        ),
    }
    return model, stats, best_thr, metrics, {"val_clips": len(va_rows), "test_clips": len(te_rows)}


def train_machinery_snn(
    machine_type: str,
    manifest_path: pathlib.Path = MACHINERY_MANIFEST_PATH,
    models_root: pathlib.Path = MACHINERY_SNN_MODELS_DIR,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    out_dir = models_root / machine_type
    if (out_dir / "weights.pt").exists() and not overwrite:
        raise FileExistsError(f"Machinery SNN checkpoint already exists at {out_dir}. Pass --overwrite.")

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        all_rows = [
            r for r in csv.DictReader(fh)
            if r.get("machine_type") == machine_type and r.get("status") == "saved" and r.get("split") in ("val", "test")
        ]

    # Split 1: Recording-held-out across supported machine IDs (id_00, id_02, id_04, id_06)
    by_src = defaultdict(list)
    for r in all_rows:
        by_src[r["source_file"]].append(r)

    rng = random.Random(seed)
    tr_sess, va_sess, te_sess = [], [], []
    for mid in sorted({r["machine_id"] for r in all_rows}):
        for cond in ("normal", "abnormal"):
            srcs = sorted([s for s, rs in by_src.items() if rs[0]["machine_id"] == mid and rs[0]["condition"] == cond])
            rng.shuffle(srcs)
            n = len(srcs)
            nv = max(2, int(round(0.15 * n)))
            nt = max(2, int(round(0.15 * n)))
            for s in srcs[:nv]:
                va_sess.extend(by_src[s])
            for s in srcs[nv : nv + nt]:
                te_sess.extend(by_src[s])
            for s in srcs[nv + nt :]:
                tr_sess.extend(by_src[s])

    print(f"[{machine_type}] Training supervised SNN on recording-held-out split (train={len(tr_sess)}, val={len(va_sess)}, test={len(te_sess)})...", flush=True)
    model, stats, best_thr, sess_metrics, _ = _fit_snn_pair(tr_sess, va_sess, te_sess, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)

    # Split 2: Honest leave-one-machine-ID-out transfer check (unseen physical unit id_06)
    unseen_tr = [r for r in all_rows if r["machine_id"] in ("id_00", "id_02")]
    unseen_va = [r for r in all_rows if r["machine_id"] == "id_04"]
    unseen_te = [r for r in all_rows if r["machine_id"] == "id_06"]
    print(f"[{machine_type}] Evaluating cross-machine-ID transfer (held-out unseen id_06: {len(unseen_te)} clips)...", flush=True)
    _, _, _, unseen_id_metrics, _ = _fit_snn_pair(unseen_tr, unseen_va, unseen_te, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)

    is_experimental = bool(unseen_id_metrics["test_roc_auc"] < 0.72 or sess_metrics["test_roc_auc"] < 0.80)
    profile_status = "experimental" if is_experimental else "validated"

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "weights.pt")

    meta = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "machine",
        "machine_type": machine_type,
        "profile_status": profile_status,
        "is_genuine_snn": True,
        "detection_paradigm": "supervised_spiking_normal_vs_abnormal_snn",
        "class_names": MACHINERY_CLASS_NAMES,
        "threshold": best_thr,
        "preprocessing": {
            "feature_type": "log_mel_delta",
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mels": 64,
            "n_fft": N_FFT,
            "hop_length": 512,
            "target_frames": 62,
            "in_channels": 128,
        },
        "normalization": stats.to_dict(),
        "model_config": {
            "architecture": "SpikingConvClassifier",
            "in_channels": 128,
            "hidden_channels": 80,
            "output_size": 2,
            "beta": 0.85,
        },
        "decision_thresholds": {
            "rate_logit_scale": 4.0,
            "abnormal_score_threshold": best_thr,
            "scores_calibrated": False,
        },
        "dataset": {
            "source": "DCASE 2020 Challenge Task 2 (MIMII subset, CC BY-NC-SA 4.0)",
            "machine_ids": sorted({r["machine_id"] for r in all_rows}),
            "session_split_clips": {"train": len(tr_sess), "val": len(va_sess), "test": len(te_sess)},
            "unseen_unit_split_clips": {"train_id_00_02": len(unseen_tr), "val_id_04": len(unseen_va), "test_id_06": len(unseen_te)},
        },
        "evaluation": {
            "session_held_out": sess_metrics,
            "unseen_machine_id_06": unseen_id_metrics,
        },
        "limitations": [
            f"Valid only for DCASE-like {machine_type} acoustics; do not apply to unrelated machines.",
            "Supervised normal-vs-abnormal SpikingConvClassifier detects abnormal vs normal deviation, not exact failing bearings/components.",
            "Different physical units or microphone distances shift baseline acoustics (see unseen_machine_id_06 vs session_held_out metrics).",
        ],
    }

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"machinery_{machine_type}_snn_eval.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{machine_type}] status={profile_status} | session_test_acc={sess_metrics['test_accuracy']*100:.2f}% "
        f"(AUC={sess_metrics['test_roc_auc']:.4f}, FAR={sess_metrics['false_alarm_rate_normal']*100:.2f}%) | "
        f"unseen_id06_AUC={unseen_id_metrics['test_roc_auc']:.4f}",
        flush=True,
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train genuine SNN Mode 2 machinery condition models.")
    p.add_argument("--machines", nargs="+", default=["fan", "pump"])
    p.add_argument("--manifest", type=pathlib.Path, default=MACHINERY_MANIFEST_PATH)
    p.add_argument("--models-root", type=pathlib.Path, default=MACHINERY_SNN_MODELS_DIR)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for m in args.machines:
        train_machinery_snn(
            m, manifest_path=args.manifest, models_root=args.models_root, epochs=args.epochs, overwrite=args.overwrite
        )

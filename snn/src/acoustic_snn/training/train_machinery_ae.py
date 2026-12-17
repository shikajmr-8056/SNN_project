"""Train and evaluate per-machine unsupervised anomaly detection models on normal machine audio."""

import argparse
import csv
import json
import pathlib
import time
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from acoustic_snn.networks.machinery_ae import MachineryAnomalyAutoencoder
from acoustic_snn.preprocessing.pipeline_transform import (
    extract_log_mel_features,
    extract_mfcc_features,
    fit_normalization_stats,
    prepare_audio_window,
    stack_context_frames,
)
from acoustic_snn.utils.config import (
    HOP_LENGTH,
    MACHINERY_LOGMEL_MODELS_DIR,
    MACHINERY_MANIFEST_PATH,
    N_FFT,
    N_MFCC,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def _load_clip_spec(rel_path: str, n_mels: int = 64, use_log_mel: bool = True) -> np.ndarray:
    path = PROJECT_ROOT / rel_path
    sig, sr = sf.read(str(path), dtype="float32", always_2d=False)
    clip = prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES)
    if use_log_mel:
        return extract_log_mel_features(clip, SAMPLE_RATE, n_mels=n_mels, n_fft=N_FFT, hop_length=HOP_LENGTH)
    return extract_mfcc_features(clip, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)


def train_machine_type(
    machine_type: str,
    manifest_path: pathlib.Path = MACHINERY_MANIFEST_PATH,
    models_root: pathlib.Path = MACHINERY_LOGMEL_MODELS_DIR,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_mels: int = 64,
    context_frames: int = 5,
    latent_dim: int = 16,
    hidden_dim: int = 96,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    out_dir = models_root / machine_type
    if (out_dir / "weights.pt").exists() and not overwrite:
        raise FileExistsError(f"Machinery model already exists at {out_dir}. Pass --overwrite.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("machine_type") == machine_type and r.get("status") == "saved"]

    train_rows = [r for r in rows if r.get("split") == "train" and r.get("condition") == "normal"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    test_rows = [r for r in rows if r.get("split") == "test"]

    if not train_rows or not val_rows or not test_rows:
        raise ValueError(
            f"Incomplete splits for machine_type={machine_type}: "
            f"train_normal={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}"
        )

    train_specs = [_load_clip_spec(r["clip_relpath"], n_mels=n_mels, use_log_mel=True) for r in train_rows]
    stats = fit_normalization_stats(train_specs)
    train_frames = np.concatenate(
        [stack_context_frames((s - stats.mean) / stats.std, context_frames) for s in train_specs],
        axis=0,
    ).astype(np.float32)

    input_dim = n_mels * context_frames
    ae = MachineryAnomalyAutoencoder(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(train_frames)), batch_size=batch_size, shuffle=True)

    for epoch in range(1, epochs + 1):
        ae.train()
        tot = 0.0
        for (xb,) in loader:
            recon = ae(xb)
            loss = loss_fn(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
        if epoch in (1, epochs // 2, epochs):
            print(f"  [{machine_type}] Epoch [{epoch:02d}/{epochs}] recon_mse={tot/max(len(loader),1):.5f}", flush=True)

    def score_split(split_rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        scores, labels = [], []
        for r in split_rows:
            s = _load_clip_spec(r["clip_relpath"], n_mels=n_mels, use_log_mel=True)
            z = (s - stats.mean) / stats.std
            stacked = stack_context_frames(z, context_frames)
            scores.append(ae.anomaly_score(stacked))
            labels.append(1 if r["condition"] == "abnormal" else 0)
        return np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)

    val_scores, val_labels = score_split(val_rows)
    test_scores, test_labels = score_split(test_rows)

    candidates = np.quantile(val_scores, np.linspace(0.2, 0.95, 31))
    best_thr = float(np.quantile(val_scores[val_labels == 0], 0.90)) if (val_labels == 0).any() else float(np.median(val_scores))
    best_score = -1e9
    for thr in candidates:
        preds = (val_scores > thr).astype(int)
        tn = int(((preds == 0) & (val_labels == 0)).sum())
        fp = int(((preds == 1) & (val_labels == 0)).sum())
        fn = int(((preds == 0) & (val_labels == 1)).sum())
        tp = int(((preds == 1) & (val_labels == 1)).sum())
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        obj = tpr - 1.2 * fpr
        if obj > best_score:
            best_score = obj
            best_thr = float(thr)

    test_preds = (test_scores > best_thr).astype(int)
    auc = float(roc_auc_score(test_labels, test_scores))
    pauc = float(roc_auc_score(test_labels, test_scores, max_fpr=0.1))
    tn = int(((test_preds == 0) & (test_labels == 0)).sum())
    fp = int(((test_preds == 1) & (test_labels == 0)).sum())
    fn = int(((test_preds == 0) & (test_labels == 1)).sum())
    tp = int(((test_preds == 1) & (test_labels == 1)).sum())
    false_alarm_rate = fp / max(fp + tn, 1)
    miss_rate = fn / max(fn + tp, 1)
    cls_rep = classification_report(
        test_labels, test_preds, target_names=["normal", "abnormal"], output_dict=True, zero_division=0
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ae.state_dict(), out_dir / "weights.pt")

    meta = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine_type": machine_type,
        "detection_paradigm": "unsupervised_anomaly_detection_trained_on_normal_only",
        "threshold": best_thr,
        "preprocessing": {
            "feature_type": "log_mel_context",
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mels": n_mels,
            "context_frames": context_frames,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
        },
        "normalization": stats.to_dict(),
        "model_config": {
            "architecture": "MachineryAnomalyAutoencoder",
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "latent_dim": latent_dim,
        },
        "dataset": {
            "source": "DCASE 2020 Challenge Task 2 (MIMII subset, CC BY-NC-SA 4.0)",
            "train_normal_clips": len(train_rows),
            "val_clips": len(val_rows),
            "test_clips": len(test_rows),
            "val_machine_ids": sorted({r["machine_id"] for r in val_rows}),
            "test_machine_ids": sorted({r["machine_id"] for r in test_rows}),
        },
        "evaluation": {
            "test_roc_auc": round(auc, 4),
            "test_pauc_max_fpr_0_1": round(pauc, 4),
            "test_false_alarm_rate": round(false_alarm_rate, 4),
            "test_miss_rate": round(miss_rate, 4),
            "test_confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "test_classification_report": cls_rep,
        },
        "limitations": [
            f"Valid only for DCASE-like {machine_type} acoustics; do not apply to unrelated machine types.",
            "Trained strictly on normal sounds without fault-type labels; detects deviation from normal, not specific faulty components.",
            "Cross-machine-ID threshold transfer (trained across all IDs, threshold tuned on id_00/id_02, tested on unseen id_04/id_06) can shift operating FAR/miss rates on new physical units.",
        ],
    }

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"machinery_{machine_type}_logmel_eval.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"  [{machine_type}] Log-Mel Test AUC={auc:.4f}, pAUC={pauc:.4f}, "
        f"FAR={false_alarm_rate*100:.1f}%, Miss={miss_rate*100:.1f}%",
        flush=True,
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train unsupervised normal-only machinery anomaly detector.")
    p.add_argument("--machines", nargs="+", default=["fan", "pump"])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for m in args.machines:
        train_machine_type(m, epochs=args.epochs, overwrite=args.overwrite)

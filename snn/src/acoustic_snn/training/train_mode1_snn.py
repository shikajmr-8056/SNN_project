"""Train and evaluate the Mode 1 Alarm & Siren Priority SNN (CPU-friendly)."""

import argparse
from collections import Counter
import json
import pathlib
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import classification_report, confusion_matrix
import snntorch.functional as SF
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from acoustic_snn.datasets.manifest_dataset import (
    compute_source_group_key,
    load_manifest_rows,
    split_rows_by_source_group,
)
from acoustic_snn.networks.spiking_cnn import SpikingSpectroTemporalSNN
from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    extract_log_mel_delta_features,
    fit_normalization_stats,
    prepare_audio_window,
    score_spike_outputs,
)
from acoustic_snn.utils.config import (
    EVENT_PRIORITY_MODEL_DIR,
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


class _LogMelDeltaDataset(Dataset):
    """Caches float32 Log-Mel + delta-Log-Mel arrays with optional train-only waveform gain/noise."""

    def __init__(
        self,
        rows: list[dict],
        class_names: list[str],
        norm_stats: NormalizationStats | None = None,
        n_mels: int = 64,
        hop_length: int = 512,
        target_frames: int = 62,
        augment: bool = False,
        seed: int = RANDOM_SEED,
    ):
        self.rows = rows
        self.class_names = class_names
        self.label_to_idx = {c: i for i, c in enumerate(class_names)}
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.target_frames = target_frames
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        self.feats: list[np.ndarray] = []
        self.labels: list[int] = []
        for r in rows:
            rel = (r.get("clip_relpath") or "").strip()
            wav_path = PROJECT_ROOT / rel
            sig, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            clip = prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES)
            feat = extract_log_mel_delta_features(
                clip, SAMPLE_RATE, n_mels=n_mels, n_fft=N_FFT, hop_length=hop_length, target_frames=target_frames
            )
            self.feats.append(feat)
            self.labels.append(self.label_to_idx[r["project_label"].strip()])

        self.norm_stats = norm_stats if norm_stats is not None else fit_normalization_stats(self.feats)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        feat = self.feats[idx].copy()
        if self.augment:
            # Fast train-only spectro-temporal augmentation (matches gain jitter + time shift + SpecAugment)
            if self.rng.random() < 0.70:
                db_shift = float(self.rng.uniform(-9.0, 5.0))
                feat[: self.n_mels] += db_shift
            if self.rng.random() < 0.50:
                shift = int(self.rng.integers(-8, 9))
                if shift != 0:
                    feat = np.roll(feat, shift, axis=1)
            if self.rng.random() < 0.45:
                t0 = int(self.rng.integers(0, max(1, self.target_frames - 8)))
                w = int(self.rng.integers(2, 9))
                feat[:, t0 : t0 + w] = self.norm_stats.mean
            if self.rng.random() < 0.45:
                f0 = int(self.rng.integers(0, max(1, self.n_mels - 8)))
                h = int(self.rng.integers(2, 9))
                feat[f0 : f0 + h, :] = self.norm_stats.mean[f0 : f0 + h]
                feat[self.n_mels + f0 : self.n_mels + f0 + h, :] = 0.0
        z = (feat - self.norm_stats.mean) / self.norm_stats.std
        return torch.from_numpy(np.clip(z, -8.0, 8.0).astype(np.float32)), self.labels[idx]


def _eval_loader(model: SpikingSpectroTemporalSNN, loader: DataLoader, class_names: list[str], rate_logit_scale: float = 4.0) -> dict:
    model.eval()
    all_preds, all_labels, all_scores, all_margins, all_spk, all_mem = [], [], [], [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            spk_out, mem_out = model(xb)
            probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_logit_scale)
            sorted_p, _ = torch.sort(probs, dim=1, descending=True)
            top1_p = sorted_p[:, 0]
            margin = sorted_p[:, 0] - (sorted_p[:, 1] if probs.shape[1] > 1 else 0.0)
            preds = probs.argmax(dim=1)
            steps = max(int(spk_out.shape[0]), 1)
            all_spk.append(spk_out.sum(dim=0).cpu() / float(steps))
            all_mem.append(mem_out[-1].cpu())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(yb.numpy().tolist())
            all_scores.extend(top1_p.cpu().numpy().tolist())
            all_margins.extend(margin.cpu().numpy().tolist())

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    rep = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0
    )
    return {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": rep,
        "y_true": y_true,
        "y_pred": y_pred,
        "top1_scores": np.asarray(all_scores, dtype=float),
        "margins": np.asarray(all_margins, dtype=float),
        "val_rates": torch.cat(all_spk, dim=0),
        "val_mem": torch.cat(all_mem, dim=0),
    }


def _fit_rate_scale(rates: torch.Tensor, mem: torch.Tensor, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return 4.0
    targets = torch.tensor(y_true, dtype=torch.long)
    base = rates + 0.02 * torch.tanh(mem)
    res = minimize_scalar(
        lambda a: float(torch.nn.functional.cross_entropy(base * float(a), targets).item()),
        bounds=(0.5, 12.0),
        method="bounded",
    )
    return round(float(res.x), 3)


def _select_unknown_thresholds(val_eval: dict) -> tuple[float, float]:
    scores = val_eval["top1_scores"]
    margins = val_eval["margins"]
    correct = val_eval["y_true"] == val_eval["y_pred"]
    if len(scores) == 0:
        return 0.40, 0.06
    best_conf, best_margin, best_util = 0.40, 0.06, -1e9
    for conf in (0.35, 0.40, 0.45, 0.50):
        for marg in (0.04, 0.08, 0.12):
            acc_mask = (scores >= conf) & (margins >= marg)
            if not acc_mask.any():
                continue
            acc = float(correct[acc_mask].mean())
            cov = float(acc_mask.mean())
            util = acc + 0.35 * cov
            if util > best_util:
                best_util = util
                best_conf, best_margin = conf, marg
    return best_conf, best_margin


def _save_cm_plot(cm: list[list[int]], class_names: list[str], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Mode 1 Priority SNN Test Confusion Matrix")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train_mode1_model(
    manifest_path: pathlib.Path = MODE1_MANIFEST_PATH,
    output_dir: pathlib.Path = EVENT_PRIORITY_MODEL_DIR,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1.2e-3,
    base_channels: int = 32,
    n_mels: int = 64,
    hop_length: int = 512,
    target_frames: int = 62,
    beta: float = 0.85,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> dict:
    if (output_dir / "weights.pt").exists() and not overwrite:
        raise FileExistsError(f"Checkpoint already exists at {output_dir}. Pass --overwrite.")

    torch.manual_seed(seed)
    np.random.seed(seed)

    rows = load_manifest_rows(manifest_path, valid_labels=PRIORITY_CLASS_NAMES)
    train_rows, val_rows, test_rows = split_rows_by_source_group(
        rows, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=seed, label_key="project_label"
    )

    tr_groups = {compute_source_group_key(r) for r in train_rows}
    va_groups = {compute_source_group_key(r) for r in val_rows}
    te_groups = {compute_source_group_key(r) for r in test_rows}
    assert not (tr_groups & va_groups)
    assert not (tr_groups & te_groups)
    assert not (va_groups & te_groups)

    print(f"Mode 1 clips: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}", flush=True)
    print(f"Mode 1 source groups: train={len(tr_groups)}, val={len(va_groups)}, test={len(te_groups)}", flush=True)

    train_ds = _LogMelDeltaDataset(
        train_rows, PRIORITY_CLASS_NAMES, norm_stats=None,
        n_mels=n_mels, hop_length=hop_length, target_frames=target_frames, augment=True, seed=seed,
    )
    stats = train_ds.norm_stats
    val_ds = _LogMelDeltaDataset(
        val_rows, PRIORITY_CLASS_NAMES, norm_stats=stats,
        n_mels=n_mels, hop_length=hop_length, target_frames=target_frames, augment=False, seed=seed,
    )
    test_ds = _LogMelDeltaDataset(
        test_rows, PRIORITY_CLASS_NAMES, norm_stats=stats,
        n_mels=n_mels, hop_length=hop_length, target_frames=target_frames, augment=False, seed=seed,
    )

    # Balance across classes with square-root damping to preserve alarm/siren recall without excessive BG false alarms
    group_counts = Counter(compute_source_group_key(r) for r in train_rows)
    class_mass: dict[int, float] = {}
    raw_w = []
    for r, y in zip(train_rows, train_ds.labels):
        gf = min(1.0, 2.5 / max(group_counts[compute_source_group_key(r)], 1))
        raw_w.append((y, gf))
        class_mass[y] = class_mass.get(y, 0.0) + gf
    sample_weights = [gf / max(class_mass[y] ** 0.65, 1e-8) for y, gf in raw_w]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    in_channels = n_mels * 2
    model = SpikingSpectroTemporalSNN(
        n_mels=n_mels,
        base_channels=base_channels,
        output_size=len(PRIORITY_CLASS_NAMES),
        beta=beta,
        dropout=0.25,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.03)

    best_val_score = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xb, yb in train_loader:
            spk_out, mem_out = model(xb)
            rates = spk_out.mean(dim=0)
            scaled_logits = (rates + 0.02 * torch.tanh(mem_out[-1])) * 6.0
            loss = loss_fn(scaled_logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item())
        scheduler.step()
        avg_loss = tot_loss / max(len(train_loader), 1)
        val_eval = _eval_loader(model, val_loader, PRIORITY_CLASS_NAMES)
        val_acc = val_eval["accuracy"]
        val_f1 = float(val_eval["classification_report"]["macro avg"]["f1-score"])
        score = 0.5 * val_acc + 0.5 * val_f1
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        })
        print(f"Epoch [{epoch:02d}/{epochs}] loss={avg_loss:.4f} val_acc={val_acc*100:.2f}% val_macro_f1={val_f1*100:.2f}%", flush=True)
        if score >= best_val_score:
            best_val_score = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pre = _eval_loader(model, val_loader, PRIORITY_CLASS_NAMES)
    rate_scale = _fit_rate_scale(val_pre["val_rates"], val_pre["val_mem"], val_pre["y_true"])
    val_eval = _eval_loader(model, val_loader, PRIORITY_CLASS_NAMES, rate_logit_scale=rate_scale)
    conf_thr, margin_thr = _select_unknown_thresholds(val_eval)

    # Untouched held-out test evaluation
    test_eval = _eval_loader(model, test_loader, PRIORITY_CLASS_NAMES, rate_logit_scale=rate_scale)

    al_idx = PRIORITY_CLASS_NAMES.index("alarm")
    si_idx = PRIORITY_CLASS_NAMES.index("siren")
    bg_idx = PRIORITY_CLASS_NAMES.index("background")
    yt, yp = test_eval["y_true"], test_eval["y_pred"]

    alarm_mask = yt == al_idx
    siren_mask = yt == si_idx
    bg_mask = yt == bg_idx
    alarm_missed = int((alarm_mask & (yp != al_idx)).sum())
    siren_missed = int((siren_mask & (yp != si_idx)).sum())
    false_emerg_bg = int((bg_mask & ((yp == al_idx) | (yp == si_idx))).sum())

    accepted = (test_eval["top1_scores"] >= conf_thr) & (test_eval["margins"] >= margin_thr)
    gated_acc = float((yt[accepted] == yp[accepted]).mean()) if accepted.any() else 0.0

    # Unseen-source breakdown by dataset_source
    by_src_acc: dict[str, dict] = {}
    for dsrc in sorted({r["dataset_source"] for r in test_rows}):
        idx_list = [i for i, r in enumerate(test_rows) if r["dataset_source"] == dsrc]
        if not idx_list:
            continue
        sub_acc = float((yt[idx_list] == yp[idx_list]).mean())
        by_src_acc[dsrc] = {"clips": len(idx_list), "accuracy": round(sub_acc, 4)}

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "weights.pt")

    summary = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "alarm_siren",
        "is_genuine_snn": True,
        "class_names": PRIORITY_CLASS_NAMES,
        "preprocessing": {
            "feature_type": "log_mel_delta",
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mels": n_mels,
            "n_fft": N_FFT,
            "hop_length": hop_length,
            "target_frames": target_frames,
            "in_channels": in_channels,
        },
        "normalization": stats.to_dict(),
        "model_config": {
            "architecture": "SpikingSpectroTemporalSNN",
            "n_mels": n_mels,
            "base_channels": base_channels,
            "in_channels": in_channels,
            "output_size": len(PRIORITY_CLASS_NAMES),
            "beta": beta,
        },
        "decision_thresholds": {
            "rate_logit_scale": rate_scale,
            "unknown_confidence_threshold": conf_thr,
            "unknown_margin_threshold": margin_thr,
            "scores_calibrated": False,
        },
        "dataset": {
            "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
            "train_clips": len(train_rows),
            "val_clips": len(val_rows),
            "test_clips": len(test_rows),
            "train_source_groups": len(tr_groups),
            "val_source_groups": len(va_groups),
            "test_source_groups": len(te_groups),
            "train_class_counts": dict(Counter(r["project_label"] for r in train_rows)),
            "val_class_counts": dict(Counter(r["project_label"] for r in val_rows)),
            "test_class_counts": dict(Counter(r["project_label"] for r in test_rows)),
        },
        "evaluation": {
            "val_accuracy": round(val_eval["accuracy"], 4),
            "test_accuracy": round(test_eval["accuracy"], 4),
            "test_confusion_matrix": test_eval["confusion_matrix"],
            "test_classification_report": test_eval["classification_report"],
            "alarm_recall": round(float((alarm_mask & (yp == al_idx)).sum() / max(alarm_mask.sum(), 1)), 4),
            "alarm_missed_count": alarm_missed,
            "alarm_total": int(alarm_mask.sum()),
            "siren_recall": round(float((siren_mask & (yp == si_idx)).sum() / max(siren_mask.sum(), 1)), 4),
            "siren_missed_count": siren_missed,
            "siren_total": int(siren_mask.sum()),
            "false_emergency_on_background_count": false_emerg_bg,
            "false_emergency_on_background_rate": round(float(false_emerg_bg / max(bg_mask.sum(), 1)), 4),
            "unknown_gated_coverage": round(float(accepted.mean()), 4),
            "unknown_gated_accuracy": round(gated_acc, 4),
            "by_dataset_source_test_accuracy": by_src_acc,
        },
        "history": history,
        "limitations": [
            "Single-label per 2-second window; simultaneous alarm + siren mixtures are not separately decoded.",
            "Raw spike-rate softmax scores are uncalibrated scores, not certified probabilities.",
            "Prototype system only; not a certified emergency or life-safety detector.",
        ],
    }

    (output_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode1_priority_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_cm_plot(test_eval["confusion_matrix"], PRIORITY_CLASS_NAMES, GRAPHS_DIR / "mode1_priority_confusion_matrix.png")
    print(f"\nMode 1 Test Accuracy: {test_eval['accuracy']*100:.2f}% | Alarm missed: {alarm_missed}/{int(alarm_mask.sum())} | Siren missed: {siren_missed}/{int(siren_mask.sum())} | BG false emerg: {false_emerg_bg}/{int(bg_mask.sum())}", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train Mode 1 Alarm & Siren Priority SNN.")
    p.add_argument("--manifest", type=pathlib.Path, default=MODE1_MANIFEST_PATH)
    p.add_argument("--output-dir", type=pathlib.Path, default=EVENT_PRIORITY_MODEL_DIR)
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    train_mode1_model(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        overwrite=args.overwrite,
    )

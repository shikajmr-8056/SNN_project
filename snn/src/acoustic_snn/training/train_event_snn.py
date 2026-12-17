"""Train and evaluate the multi-class SNN acoustic event classifier (CPU-friendly)."""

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
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from acoustic_snn.datasets.manifest_dataset import (
    AcousticSpikeDataset,
    collate_time_first,
    compute_source_group_key,
    load_manifest_rows,
    split_rows_by_source_group,
)
from acoustic_snn.networks.lif_model import LIFClassifier
from acoustic_snn.preprocessing.pipeline_transform import score_spike_outputs
from acoustic_snn.utils.config import (
    BETA,
    EVENT_4CLS_MODEL_DIR,
    EVENT_CLASS_NAMES,
    GRAPHS_DIR,
    HIDDEN_SIZE,
    HOP_LENGTH,
    LIVE_STEPS_PER_FRAME,
    N_FFT,
    N_MFCC,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
    UNIFIED_MANIFEST_PATH,
)


def _evaluate_loader(
    model: LIFClassifier,
    loader: DataLoader,
    class_names: list[str],
    rate_logit_scale: float = 3.5,
) -> dict:
    model.eval()
    all_preds, all_labels, all_scores, all_margins, all_spk, all_mem = [], [], [], [], [], []
    with torch.no_grad():
        for data, labels in loader:
            spk_out, mem_out = model(data)
            probs = score_spike_outputs(spk_out, mem_out, rate_logit_scale=rate_logit_scale)
            sorted_p, _ = torch.sort(probs, dim=1, descending=True)
            top1_p = sorted_p[:, 0]
            margin = sorted_p[:, 0] - (sorted_p[:, 1] if probs.shape[1] > 1 else 0.0)
            preds = probs.argmax(dim=1)

            num_steps = max(int(spk_out.shape[0]), 1)
            all_spk.append(spk_out.sum(dim=0).cpu() / float(num_steps))
            all_mem.append(mem_out[-1].cpu())
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
            all_scores.extend(top1_p.cpu().numpy().tolist())
            all_margins.extend(margin.cpu().numpy().tolist())

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    acc = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "y_true": y_true,
        "y_pred": y_pred,
        "top1_scores": np.asarray(all_scores, dtype=float),
        "margins": np.asarray(all_margins, dtype=float),
        "val_rates": torch.cat(all_spk, dim=0) if all_spk else torch.zeros((0, len(class_names))),
        "val_mem": torch.cat(all_mem, dim=0) if all_mem else torch.zeros((0, len(class_names))),
    }


def _fit_rate_logit_scale(rates: torch.Tensor, mem: torch.Tensor, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return 3.5
    targets = torch.tensor(y_true, dtype=torch.long)
    base = rates + 0.02 * torch.tanh(mem)
    res = minimize_scalar(
        lambda alpha: float(torch.nn.functional.cross_entropy(base * float(alpha), targets).item()),
        bounds=(0.5, 12.0),
        method="bounded",
    )
    return round(float(res.x), 3)


def _select_unknown_thresholds(val_eval: dict) -> tuple[float, float]:
    """Choose simple confidence/margin thresholds on validation set to reduce false emergency alerts."""
    scores = val_eval["top1_scores"]
    margins = val_eval["margins"]
    correct = val_eval["y_true"] == val_eval["y_pred"]
    if len(scores) == 0:
        return 0.45, 0.10

    best_conf, best_margin, best_utility = 0.45, 0.10, -1e9
    for conf in (0.35, 0.40, 0.45, 0.50, 0.55):
        for marg in (0.05, 0.10, 0.15):
            accepted = (scores >= conf) & (margins >= marg)
            if accepted.sum() == 0:
                continue
            acc_acc = float(correct[accepted].mean())
            coverage = float(accepted.mean())
            # Prefer high accepted accuracy while keeping >=70% coverage when possible
            utility = acc_acc + 0.3 * coverage
            if utility > best_utility:
                best_utility = utility
                best_conf, best_margin = conf, marg
    return best_conf, best_margin


def _save_confusion_plot(cm: list[list[int]], class_names: list[str], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Event SNN Test Confusion Matrix")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train_event_model(
    manifest_path: pathlib.Path = UNIFIED_MANIFEST_PATH,
    output_dir: pathlib.Path = EVENT_4CLS_MODEL_DIR,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    hidden_size: int = HIDDEN_SIZE,
    steps_per_frame: int = LIVE_STEPS_PER_FRAME,
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
    onset_augment: bool = True,
    dropout: float = 0.15,
) -> dict:
    if (output_dir / "weights.pt").exists() and not overwrite:
        raise FileExistsError(
            f"Checkpoint already exists at {output_dir}. Pass --overwrite or use a new output dir."
        )

    torch.manual_seed(seed)
    np.random.seed(seed)

    rows = load_manifest_rows(manifest_path, valid_labels=EVENT_CLASS_NAMES)
    train_rows, val_rows, test_rows = split_rows_by_source_group(
        rows, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed, label_key="project_label"
    )

    # Assert strict source isolation
    train_groups = {compute_source_group_key(r) for r in train_rows}
    val_groups = {compute_source_group_key(r) for r in val_rows}
    test_groups = {compute_source_group_key(r) for r in test_rows}
    assert not (train_groups & val_groups), "Source leakage between train and val!"
    assert not (train_groups & test_groups), "Source leakage between train and test!"
    assert not (val_groups & test_groups), "Source leakage between val and test!"

    print(f"Split clips: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")
    print(f"Split source groups: train={len(train_groups)}, val={len(val_groups)}, test={len(test_groups)}")

    train_ds = AcousticSpikeDataset(
        train_rows, class_names=EVENT_CLASS_NAMES, norm_stats=None,
        steps_per_frame=steps_per_frame, deterministic=False, seed=seed, onset_augment=onset_augment,
    )
    norm_stats = train_ds.norm_stats
    val_ds = AcousticSpikeDataset(
        val_rows, class_names=EVENT_CLASS_NAMES, norm_stats=norm_stats,
        steps_per_frame=steps_per_frame, deterministic=True, seed=seed,
    )
    test_ds = AcousticSpikeDataset(
        test_rows, class_names=EVENT_CLASS_NAMES, norm_stats=norm_stats,
        steps_per_frame=steps_per_frame, deterministic=True, seed=seed,
    )

    # Compute capped per-source-group weights, then normalize per class so every
    # class has equal total sampling mass despite one long source recording.
    label_counts = Counter(train_ds.labels)
    group_counts = Counter(compute_source_group_key(r) for r in train_rows)
    raw_weights = []
    class_mass: dict[int, float] = {}
    for r, y in zip(train_rows, train_ds.labels):
        g_count = group_counts[compute_source_group_key(r)]
        g_factor = min(1.0, 4.0 / max(g_count, 1))
        raw_weights.append((y, g_factor))
        class_mass[y] = class_mass.get(y, 0.0) + g_factor
    sample_weights = [g_factor / max(class_mass[y], 1e-8) for y, g_factor in raw_weights]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, collate_fn=collate_time_first)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_time_first)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_time_first)

    model = LIFClassifier(
        input_size=N_MFCC,
        hidden_size=hidden_size,
        output_size=len(EVENT_CLASS_NAMES),
        beta=BETA,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = SF.ce_rate_loss()

    best_val_score = -1.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for data, labels in train_loader:
            spk_out, _ = model(data)
            loss = loss_fn(spk_out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(len(train_loader), 1)
        scheduler.step()
        val_eval = _evaluate_loader(model, val_loader, EVENT_CLASS_NAMES)
        val_acc = val_eval["accuracy"]
        val_macro_f1 = float(val_eval["classification_report"]["macro avg"]["f1-score"])
        val_score = 0.5 * val_acc + 0.5 * val_macro_f1
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
        })
        print(f"Epoch [{epoch:02d}/{epochs}] train_loss={avg_loss:.4f} val_acc={val_acc*100:.2f}% val_macro_f1={val_macro_f1*100:.2f}%")
        if val_score >= best_val_score:
            best_val_score = val_score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_pre = _evaluate_loader(model, val_loader, EVENT_CLASS_NAMES)
    rate_scale = _fit_rate_logit_scale(val_pre["val_rates"], val_pre["val_mem"], val_pre["y_true"])
    val_eval = _evaluate_loader(model, val_loader, EVENT_CLASS_NAMES, rate_logit_scale=rate_scale)
    conf_thr, margin_thr = _select_unknown_thresholds(val_eval)
    test_eval = _evaluate_loader(model, test_loader, EVENT_CLASS_NAMES, rate_logit_scale=rate_scale)

    # Compute false emergency alerts on background & machinery test clips
    bg_idx = EVENT_CLASS_NAMES.index("background")
    mach_idx = EVENT_CLASS_NAMES.index("machinery")
    alarm_idx = EVENT_CLASS_NAMES.index("alarm")
    siren_idx = EVENT_CLASS_NAMES.index("siren")
    non_emerg_mask = (test_eval["y_true"] == bg_idx) | (test_eval["y_true"] == mach_idx)
    false_emerg_mask = non_emerg_mask & ((test_eval["y_pred"] == alarm_idx) | (test_eval["y_pred"] == siren_idx))
    false_emergency_rate = float(false_emerg_mask.sum() / max(non_emerg_mask.sum(), 1))

    accepted = (test_eval["top1_scores"] >= conf_thr) & (test_eval["margins"] >= margin_thr)
    gated_acc = float((test_eval["y_true"][accepted] == test_eval["y_pred"][accepted]).mean()) if accepted.any() else 0.0

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "weights.pt")

    summary = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "class_names": EVENT_CLASS_NAMES,
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "clip_samples": TARGET_SAMPLES,
            "n_mfcc": N_MFCC,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "steps_per_frame": steps_per_frame,
        },
        "normalization": norm_stats.to_dict(),
        "model_config": {
            "architecture": "LIFClassifier",
            "input_size": N_MFCC,
            "hidden_size": hidden_size,
            "output_size": len(EVENT_CLASS_NAMES),
            "beta": BETA,
        },
        "decision_thresholds": {
            "rate_logit_scale": rate_scale,
            "unknown_confidence_threshold": conf_thr,
            "unknown_margin_threshold": margin_thr,
            "scores_calibrated": False,
        },
        "dataset": {
            "manifest": str(manifest_path.relative_to(manifest_path.parents[2])),
            "train_clips": len(train_rows),
            "val_clips": len(val_rows),
            "test_clips": len(test_rows),
            "train_source_groups": len(train_groups),
            "val_source_groups": len(val_groups),
            "test_source_groups": len(test_groups),
            "train_class_counts": {EVENT_CLASS_NAMES[k]: int(v) for k, v in sorted(label_counts.items())},
        },
        "evaluation": {
            "val_accuracy": round(val_eval["accuracy"], 4),
            "test_accuracy": round(test_eval["accuracy"], 4),
            "test_confusion_matrix": test_eval["confusion_matrix"],
            "test_classification_report": test_eval["classification_report"],
            "false_emergency_rate_on_bg_and_machinery": round(false_emergency_rate, 4),
            "unknown_gated_coverage": round(float(accepted.mean()), 4),
            "unknown_gated_accuracy": round(gated_acc, 4),
        },
        "history": history,
        "limitations": [
            "Single-label per 2-second window; simultaneous events (e.g. alarm + machinery) are not separately decoded.",
            "Alarm class relies primarily on ESC-50 clock_alarm plus 1 project alarm recording; not validated as a life-safety fire detector.",
            "Raw spike-softmax scores are uncalibrated confidence scores.",
        ],
    }

    (output_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_stem = output_dir.name
    (REPORTS_DIR / f"{report_stem}_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_confusion_plot(test_eval["confusion_matrix"], EVENT_CLASS_NAMES, GRAPHS_DIR / f"{report_stem}_confusion_matrix.png")

    print(f"\nTest Accuracy: {test_eval['accuracy']*100:.2f}%")
    print(f"False alarm/siren rate on background+machinery: {false_emergency_rate*100:.2f}%")
    print(f"Saved event SNN model to {output_dir}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train 4-class event SNN classifier from unified manifest.")
    p.add_argument("--manifest", type=pathlib.Path, default=UNIFIED_MANIFEST_PATH)
    p.add_argument("--output-dir", type=pathlib.Path, default=EVENT_4CLS_MODEL_DIR)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    train_event_model(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        overwrite=args.overwrite,
    )

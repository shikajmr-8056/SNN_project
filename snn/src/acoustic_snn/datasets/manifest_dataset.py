"""Source-group-aware Dataset, splitting, and time-first DataLoader collation."""

from collections import defaultdict
import csv
import pathlib
import random
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from acoustic_snn.preprocessing.pipeline_transform import (
    NormalizationStats,
    encode_probs_to_spikes,
    extract_mfcc_features,
    fit_normalization_stats,
    normalize_mfcc,
    prepare_audio_window,
)
from acoustic_snn.utils.config import (
    EVENT_CLASS_NAMES,
    HOP_LENGTH,
    LIVE_STEPS_PER_FRAME,
    N_FFT,
    N_MFCC,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def compute_source_group_key(row: dict) -> str:
    """
    Return the canonical provenance group key for a manifest row.
    Rows sharing a source_group (when known) or source_hash are kept together
    in the same split. Unknown groups fall back to source_hash or source_file
    so clips from one file can never leak across splits.
    """
    sg = (row.get("source_group") or "").strip()
    if sg and sg.lower() != "unknown":
        return f"group:{sg}"
    sh = (row.get("source_hash") or "").strip()
    if sh:
        return f"hash:{sh}"
    sf_path = (row.get("source_file") or "").strip()
    if sf_path:
        return f"file:{sf_path}"
    return f"clip:{row.get('clip_id', id(row))}"


def load_manifest_rows(manifest_path: pathlib.Path, valid_labels: list[str] | None = None) -> list[dict]:
    """Load saved rows from a manifest CSV, optionally filtering by project_label/category."""
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    allowed = set(valid_labels) if valid_labels is not None else None
    for r in rows:
        if r.get("status") not in ("saved", "skipped_exists", "ready"):
            continue
        label = (r.get("project_label") or r.get("category") or "").strip()
        if allowed is not None and label not in allowed:
            continue
        out.append(r)
    return out


def split_rows_by_source_group(
    rows: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = RANDOM_SEED,
    label_key: str = "project_label",
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Stratified-by-class, grouped-by-source split into (train, val, test).
    All clips sharing the same source_group / source_hash are assigned to the same split.
    Raises ValueError if any class has fewer than 3 independent source groups when
    all three ratios are > 0.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    # Group rows first by source key across the entire dataset so a multi-label
    # source group (if any) never splits across partitions.
    by_group: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_group[compute_source_group_key(r)].append(r)

    # Determine dominant label per group for class-balanced group assignment.
    groups_by_label: dict[str, list[str]] = defaultdict(list)
    for gkey, grows in by_group.items():
        lbl = (grows[0].get(label_key) or grows[0].get("category") or "unknown").strip()
        groups_by_label[lbl].append(gkey)

    rng = random.Random(seed)
    train_rows, val_rows, test_rows = [], [], []
    needed_splits = sum(1 for r in (train_ratio, val_ratio, test_ratio) if r > 0)

    for lbl, gkeys in sorted(groups_by_label.items()):
        if len(gkeys) < needed_splits:
            raise ValueError(
                f"Class '{lbl}' has only {len(gkeys)} independent source group(s); "
                f"need at least {needed_splits} for a non-empty source-grouped split."
            )
        gkeys_sorted = sorted(gkeys)
        rng.shuffle(gkeys_sorted)

        n = len(gkeys_sorted)
        n_val = max(1, round(n * val_ratio)) if val_ratio > 0 else 0
        n_test = max(1, round(n * test_ratio)) if test_ratio > 0 else 0
        while n_val + n_test >= n:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        val_keys = gkeys_sorted[:n_val]
        test_keys = gkeys_sorted[n_val : n_val + n_test]
        train_keys = gkeys_sorted[n_val + n_test :]

        for k in train_keys:
            train_rows.extend(by_group[k])
        for k in val_keys:
            val_rows.extend(by_group[k])
        for k in test_keys:
            test_rows.extend(by_group[k])

    return train_rows, val_rows, test_rows


def _resolve_clip_path(row: dict, project_root: pathlib.Path) -> pathlib.Path:
    rel = (row.get("clip_relpath") or "").strip()
    if rel:
        return project_root / rel
    cat = (row.get("category") or row.get("project_label") or "").strip()
    fname = (row.get("clip_filename") or "").strip()
    return project_root / "dataset" / "processed" / cat / fname


class AcousticSpikeDataset(Dataset):
    """
    Loads prepared 16 kHz mono WAVs from manifest rows, caches MFCC arrays in float32
    for 8 GB RAM CPU efficiency, applies training-fitted normalization, and encodes spikes.
    """

    def __init__(
        self,
        rows: list[dict],
        class_names: list[str] = EVENT_CLASS_NAMES,
        norm_stats: NormalizationStats | None = None,
        steps_per_frame: int = LIVE_STEPS_PER_FRAME,
        deterministic: bool = False,
        seed: int = RANDOM_SEED,
        project_root: pathlib.Path = PROJECT_ROOT,
        label_key: str = "project_label",
        onset_augment: bool = False,
    ):
        self.rows = list(rows)
        self.class_names = list(class_names)
        self.label_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.steps_per_frame = steps_per_frame
        self.deterministic = deterministic
        self.onset_augment = onset_augment
        self.rng = np.random.default_rng(seed)

        self.mfccs: list[np.ndarray] = []
        self.labels: list[int] = []
        self._quiet_mfcc: np.ndarray | None = None
        if self.onset_augment:
            quiet_wav = self.rng.normal(0.0, 1e-3, TARGET_SAMPLES).astype(np.float32)
            self._quiet_mfcc = extract_mfcc_features(quiet_wav, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)

        for r in self.rows:
            lbl = (r.get(label_key) or r.get("category") or "").strip()
            if lbl not in self.label_to_idx:
                raise ValueError(f"Unknown label '{lbl}' not in {self.class_names}")
            path = _resolve_clip_path(r, project_root)
            signal, sr = sf.read(str(path), dtype="float32", always_2d=False)
            clip = prepare_audio_window(signal, int(sr), SAMPLE_RATE, TARGET_SAMPLES)
            mfcc = extract_mfcc_features(clip, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
            self.mfccs.append(mfcc)
            self.labels.append(self.label_to_idx[lbl])

        if norm_stats is None:
            if not self.mfccs:
                raise ValueError("Cannot fit NormalizationStats on an empty dataset.")
            self.norm_stats = fit_normalization_stats(self.mfccs)
        else:
            self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.mfccs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        mfcc = self.mfccs[idx]
        lbl_idx = self.labels[idx]
        lbl_name = self.class_names[lbl_idx]
        # Training-only partial-onset augmentation: simulate non-background sounds entering
        # mid-window after leading room silence so live onset detection stays responsive.
        if self.onset_augment and self._quiet_mfcc is not None and lbl_name in ("alarm", "siren", "machinery"):
            if self.rng.random() < 0.35:
                t_frames = mfcc.shape[1]
                prefix = int(self.rng.integers(max(1, t_frames // 6), max(2, (t_frames * 2) // 3)))
                aug = mfcc.copy()
                aug[:, :prefix] = self._quiet_mfcc[:, :prefix]
                aug[:, prefix:] = mfcc[:, : t_frames - prefix]
                mfcc = aug
        probs = normalize_mfcc(mfcc, self.norm_stats)
        spikes = encode_probs_to_spikes(
            probs,
            steps_per_frame=self.steps_per_frame,
            rng=self.rng,
            deterministic=self.deterministic,
        )
        return spikes, lbl_idx


def collate_time_first(batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate list of (steps, feat) and int label into (steps, batch, feat) and (batch,)."""
    xs, ys = zip(*batch)
    # stack -> (batch, steps, feat), then permute -> (steps, batch, feat)
    x_batch = torch.stack(xs, dim=0).permute(1, 0, 2).contiguous()
    y_batch = torch.tensor(ys, dtype=torch.long)
    return x_batch, y_batch

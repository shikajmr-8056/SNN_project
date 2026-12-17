"""Reproducible preparation of unified 5-class event dataset and DCASE machinery anomaly dataset.

Preserves existing dataset/raw/, dataset/processed/, and dataset/manifests/manifest.csv untouched.
Outputs:
  - dataset/processed/unified/<project_label>/*.wav
  - dataset/manifests/unified_manifest.csv
  - dataset/processed/machinery_dcase/<machine_type>/*.wav
  - dataset/manifests/machinery_manifest.csv
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import pathlib
import librosa
import numpy as np
import soundfile as sf

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
MANIFESTS_DIR = DATASET_DIR / "manifests"
EXTERNAL_DIR = DATASET_DIR / "external"

EXISTING_MANIFEST = MANIFESTS_DIR / "manifest.csv"
UNIFIED_MANIFEST = MANIFESTS_DIR / "unified_manifest.csv"
MACHINERY_MANIFEST = MANIFESTS_DIR / "machinery_manifest.csv"

SAMPLE_RATE = 16_000
CLIP_SECONDS = 2
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS  # 32,000

EXISTING_CAT_TO_PROJECT = {
    "alarms": "alarm",
    "sirens": "siren",
    "machinery": "machinery",
}

ESC50_MAP = {
    "clock_alarm": "alarm",
    "siren": "siren",
    "engine": "machinery",
    "chainsaw": "machinery",
    "washing_machine": "machinery",
    "vacuum_cleaner": "machinery",
    "rain": "background",
    "wind": "background",
    "chirping_birds": "background",
    "keyboard_typing": "background",
    "footsteps": "background",
    "clock_tick": "background",
    "pouring_water": "background",
    "water_drops": "background",
    "coughing": "background",
    "breathing": "background",
    "snoring": "background",
}

UNIFIED_COLS = [
    "clip_id",
    "clip_filename",
    "clip_relpath",
    "dataset_source",
    "original_label",
    "project_label",
    "source_id",
    "source_hash",
    "source_file",
    "source_group",
    "machine_type",
    "machine_condition",
    "start_sec",
    "end_sec",
    "padded",
    "sample_rate",
    "channels",
    "status",
    "note",
]

MACHINERY_COLS = [
    "clip_id",
    "clip_filename",
    "clip_relpath",
    "dataset_source",
    "machine_type",
    "machine_id",
    "condition",
    "split",
    "source_file",
    "source_hash",
    "source_group",
    "start_sec",
    "end_sec",
    "sample_rate",
    "channels",
    "status",
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _slice_and_save(
    src_path: pathlib.Path,
    out_dir: pathlib.Path,
    prefix: str,
    max_clips: int | None = None,
) -> list[tuple[pathlib.Path, float, float, bool]]:
    """Load mono 16 kHz audio and write non-overlapping 2 s WAV clips."""
    y, sr = librosa.load(str(src_path), sr=SAMPLE_RATE, mono=True)
    y = y.astype(np.float32)
    total = len(y)
    if total == 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    idx = 0
    offset = 0
    while offset < total:
        if max_clips is not None and idx >= max_clips:
            break
        chunk = y[offset : offset + TARGET_SAMPLES]
        padded = len(chunk) < TARGET_SAMPLES
        # Skip trailing tiny tail (<0.5 s) when multiple clips already exist
        if padded and idx > 0 and len(chunk) < SAMPLE_RATE // 2:
            break
        if padded:
            chunk = np.pad(chunk, (0, TARGET_SAMPLES - len(chunk)))
        start_sec = round(offset / SAMPLE_RATE, 3)
        end_sec = round(min((offset + TARGET_SAMPLES) / SAMPLE_RATE, total / SAMPLE_RATE), 3)
        dest = out_dir / f"{prefix}_c{idx:02d}.wav"
        if not dest.exists():
            sf.write(str(dest), chunk, SAMPLE_RATE)
        saved.append((dest, start_sec, end_sec, padded))
        idx += 1
        offset += TARGET_SAMPLES
    return saved


def collect_existing_project_rows() -> list[dict]:
    """Read existing dataset/manifests/manifest.csv without modifying it."""
    if not EXISTING_MANIFEST.is_file():
        return []
    out = []
    with open(EXISTING_MANIFEST, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") not in ("saved", "skipped_exists"):
                continue
            cat = (r.get("category") or "").strip()
            proj_lbl = EXISTING_CAT_TO_PROJECT.get(cat)
            if not proj_lbl:
                continue
            fname = r["clip_filename"]
            rel = f"dataset/processed/{cat}/{fname}"
            if not (PROJECT_ROOT / rel).is_file():
                continue
            out.append({
                "clip_id": r["clip_id"],
                "clip_filename": fname,
                "clip_relpath": rel,
                "dataset_source": "project_original",
                "original_label": cat,
                "project_label": proj_lbl,
                "source_id": r["source_id"],
                "source_hash": r["source_hash"],
                "source_file": r["source_file"],
                "source_group": r["source_group"],
                "machine_type": "unknown",
                "machine_condition": "unknown",
                "start_sec": r["start_sec"],
                "end_sec": r["end_sec"],
                "padded": r["padded"],
                "sample_rate": r["sample_rate"],
                "channels": r["channels"],
                "status": "saved",
                "note": "Preserved from original project manifest",
            })
    return out


def prepare_esc50_rows() -> list[dict]:
    esc_root = EXTERNAL_DIR / "esc50" / "ESC-50-master"
    meta_csv = esc_root / "meta" / "esc50.csv"
    if not meta_csv.is_file():
        print("[WARN] ESC-50 not found; skipping ESC-50 preparation.")
        return []

    out_base = DATASET_DIR / "processed" / "unified"
    rows = []
    with open(meta_csv, newline="", encoding="utf-8") as fh:
        esc_rows = list(csv.DictReader(fh))

    for er in esc_rows:
        orig_cat = er["category"].strip()
        proj_lbl = ESC50_MAP.get(orig_cat)
        if not proj_lbl:
            continue
        wav_path = esc_root / "audio" / er["filename"]
        if not wav_path.is_file():
            continue
        src_hash = sha256_file(wav_path)
        src_id = src_hash[:8]
        src_group = f"esc50_{er['src_file']}"
        stem = wav_path.stem
        clips = _slice_and_save(wav_path, out_base / proj_lbl, f"esc50_{stem}", max_clips=2)
        for idx, (dest, s_sec, e_sec, padded) in enumerate(clips):
            rows.append({
                "clip_id": f"esc50_{stem}_c{idx:02d}",
                "clip_filename": dest.name,
                "clip_relpath": dest.relative_to(PROJECT_ROOT).as_posix(),
                "dataset_source": "ESC-50",
                "original_label": orig_cat,
                "project_label": proj_lbl,
                "source_id": src_id,
                "source_hash": src_hash,
                "source_file": wav_path.relative_to(PROJECT_ROOT).as_posix(),
                "source_group": src_group,
                "machine_type": "generic_env" if proj_lbl == "machinery" else "",
                "machine_condition": "unknown" if proj_lbl == "machinery" else "",
                "start_sec": s_sec,
                "end_sec": e_sec,
                "padded": "TRUE" if padded else "FALSE",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "status": "saved",
                "note": f"ESC-50 fold={er['fold']} src_file={er['src_file']}",
            })
    return rows


def prepare_dcase_machinery(max_files_per_bucket: int = 80) -> tuple[list[dict], list[dict]]:
    """
    Prepare CPU-friendly subset of DCASE 2020 Task 2 ('fan', 'pump'):
      - machinery_manifest.csv: normal train, plus id_00/id_02 val & id_04/id_06 test
      - normal machine clips added to unified_manifest.csv under 'machinery'
    """
    dcase_root = EXTERNAL_DIR / "dcase2020_task2"
    if not dcase_root.is_dir():
        print("[WARN] DCASE 2020 Task 2 not found; skipping machinery preparation.")
        return [], []

    mach_rows: list[dict] = []
    unified_mach_rows: list[dict] = []

    for mtype in ("fan", "pump"):
        mdir = dcase_root / mtype
        if not mdir.is_dir():
            continue
        out_dir = DATASET_DIR / "processed" / "machinery_dcase" / mtype

        for folder_split in ("train", "test"):
            sdir = mdir / folder_split
            if not sdir.is_dir():
                continue
            wavs = sorted(sdir.glob("*.wav"))
            # Bucket by (condition, machine_id) so all IDs are evenly represented on 8 GB RAM
            buckets: dict[tuple[str, str], list[pathlib.Path]] = defaultdict(list)
            for w in wavs:
                parts = w.stem.split("_")  # normal_id_00_00000000 or anomaly_id_00_00000000
                cond = "abnormal" if parts[0] == "anomaly" else "normal"
                mid = f"{parts[1]}_{parts[2]}" if len(parts) >= 3 else "id_unknown"
                buckets[(cond, mid)].append(w)

            for (cond, mid), files in sorted(buckets.items()):
                selected = files[:max_files_per_bucket]
                if folder_split == "train":
                    split_name = "train"
                else:
                    split_name = "val" if mid in ("id_00", "id_02") else "test"

                for w in selected:
                    src_hash = sha256_file(w)
                    src_id = src_hash[:8]
                    src_group = f"dcase2020_{mtype}_{mid}_{w.stem}"
                    # Use up to 2 x 2s clips per 10s file (4 s) to keep CPU dataset compact & diverse
                    clips = _slice_and_save(w, out_dir / split_name / cond, f"{mtype}_{folder_split}_{w.stem}", max_clips=2)
                    for idx, (dest, s_sec, e_sec, _) in enumerate(clips):
                        rel = dest.relative_to(PROJECT_ROOT).as_posix()
                        mach_rows.append({
                            "clip_id": f"dcase_{mtype}_{folder_split}_{w.stem}_c{idx:02d}",
                            "clip_filename": dest.name,
                            "clip_relpath": rel,
                            "dataset_source": "DCASE2020_Task2_MIMII",
                            "machine_type": mtype,
                            "machine_id": mid,
                            "condition": cond,
                            "split": split_name,
                            "source_file": w.relative_to(PROJECT_ROOT).as_posix(),
                            "source_hash": src_hash,
                            "source_group": src_group,
                            "start_sec": s_sec,
                            "end_sec": e_sec,
                            "sample_rate": SAMPLE_RATE,
                            "channels": 1,
                            "status": "saved",
                        })
                        # Include a balanced sample of normal fan/pump clips across machine IDs in the Event SNN 'machinery' class
                        mtype_count = sum(1 for u in unified_mach_rows if u["machine_type"] == mtype)
                        if cond == "normal" and idx == 0 and mtype_count < 80:
                            unified_mach_rows.append({
                                "clip_id": f"dcase_evt_{mtype}_{folder_split}_{w.stem}_c00",
                                "clip_filename": dest.name,
                                "clip_relpath": rel,
                                "dataset_source": "DCASE2020_Task2_MIMII",
                                "original_label": f"{mtype}_normal",
                                "project_label": "machinery",
                                "source_id": src_id,
                                "source_hash": src_hash,
                                "source_file": w.relative_to(PROJECT_ROOT).as_posix(),
                                "source_group": src_group,
                                "machine_type": mtype,
                                "machine_condition": "normal",
                                "start_sec": s_sec,
                                "end_sec": e_sec,
                                "padded": "FALSE",
                                "sample_rate": SAMPLE_RATE,
                                "channels": 1,
                                "status": "saved",
                                "note": f"DCASE2020 {mtype} {mid} normal",
                            })
    return mach_rows, unified_mach_rows


def main():
    parser = argparse.ArgumentParser(description="Prepare unified event & machinery datasets.")
    parser.add_argument("--max-dcase-per-bucket", type=int, default=40)
    args = parser.parse_args()

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    proj_rows = collect_existing_project_rows()
    esc_rows = prepare_esc50_rows()
    mach_rows, dcase_unified_rows = prepare_dcase_machinery(max_files_per_bucket=args.max_dcase_per_bucket)

    unified_rows = proj_rows + esc_rows + dcase_unified_rows
    with open(UNIFIED_MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=UNIFIED_COLS)
        w.writeheader()
        w.writerows(unified_rows)

    with open(MACHINERY_MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MACHINERY_COLS)
        w.writeheader()
        w.writerows(mach_rows)

    print(f"\nUnified manifest written: {UNIFIED_MANIFEST} ({len(unified_rows)} clips)")
    by_lbl = Counter(r["project_label"] for r in unified_rows)
    grp_by_lbl = defaultdict(set)
    for r in unified_rows:
        grp_by_lbl[r["project_label"]].add(r["source_group"])
    for lbl in sorted(by_lbl):
        print(f"  {lbl:<12} clips={by_lbl[lbl]:>4}  source_groups={len(grp_by_lbl[lbl])}")

    print(f"\nMachinery manifest written: {MACHINERY_MANIFEST} ({len(mach_rows)} clips)")
    by_m = Counter((r["machine_type"], r["split"], r["condition"]) for r in mach_rows)
    for k in sorted(by_m):
        print(f"  {k[0]:<6} {k[1]:<6} {k[2]:<9} clips={by_m[k]}")


if __name__ == "__main__":
    main()

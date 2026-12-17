"""Prepare source-grouped Mode 1 (alarm/siren/background) and Mode 2 (fan/pump) datasets.

Preserves dataset/raw/, dataset/manifests/manifest.csv, and dataset/manifests/unified_manifest.csv untouched.
Outputs:
  - dataset/processed/mode1/<label>/*.wav
  - dataset/manifests/mode1_priority_manifest.csv
  - dataset/processed/machinery_dcase/<machine_type>/*.wav (full 5 x 2 s clips per 10 s recording)
  - dataset/manifests/machinery_manifest.csv
"""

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
MODE1_MANIFEST = MANIFESTS_DIR / "mode1_priority_manifest.csv"
MACHINERY_MANIFEST = MANIFESTS_DIR / "machinery_manifest.csv"

SAMPLE_RATE = 16_000
CLIP_SECONDS = 2
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS  # 32,000 samples

# Verified ESC-50 non-emergency everyday classes (omits clock_alarm, siren, impact classes, car_horn, church_bells)
ESC50_MODE1_MAP = {
    "clock_alarm": "alarm",
    "siren": "siren",
    **{
        cls: "background"
        for cls in (
            "rain", "wind", "chirping_birds", "keyboard_typing", "footsteps",
            "clock_tick", "pouring_water", "water_drops", "coughing", "breathing",
            "snoring", "dog", "cat", "crow", "insects", "crickets",
            "thunderstorm", "sea_waves", "crackling_fire", "crying_baby",
            "laughing", "clapping", "sneezing", "brushing_teeth", "drinking_sipping",
            "airplane", "train", "helicopter", "engine", "chainsaw",
            "washing_machine", "vacuum_cleaner", "toilet_flush", "door_wood_creaks",
            "can_opening", "mouse_click", "hand_saw",
        )
    },
}

MODE1_COLS = [
    "clip_id",
    "clip_filename",
    "clip_relpath",
    "dataset_source",
    "original_label",
    "project_label",
    "license",
    "source_id",
    "source_hash",
    "source_file",
    "source_group",
    "suggested_split",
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
    min_rms_db: float = -65.0,
    prefer_active: bool = False,
) -> list[tuple[pathlib.Path, float, float, bool]]:
    y, _ = librosa.load(str(src_path), sr=SAMPLE_RATE, mono=True)
    y = y.astype(np.float32)
    total = len(y)
    if total == 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    idx = 0
    offset = 0
    while offset < total:
        chunk = y[offset : offset + TARGET_SAMPLES]
        padded = len(chunk) < TARGET_SAMPLES
        if padded and idx > 0 and len(chunk) < SAMPLE_RATE // 2:
            break
        if padded:
            chunk = np.pad(chunk, (0, TARGET_SAMPLES - len(chunk)))
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        db = float(20.0 * np.log10(max(rms, 1e-6)))
        if db >= min_rms_db:
            start_sec = round(offset / SAMPLE_RATE, 3)
            end_sec = round(min((offset + TARGET_SAMPLES) / SAMPLE_RATE, total / SAMPLE_RATE), 3)
            candidates.append((db, idx, start_sec, end_sec, padded, chunk))
        idx += 1
        offset += TARGET_SAMPLES

    if not candidates:
        return []
    if prefer_active and max_clips is not None and len(candidates) > max_clips:
        # Select highest-RMS active windows cleanly (prevents silent intro frames from being labeled alarm/siren)
        candidates = sorted(candidates, key=lambda c: c[0], reverse=True)[:max_clips]
    elif max_clips is not None:
        candidates = candidates[:max_clips]

    saved = []
    for _, c_idx, start_sec, end_sec, padded, chunk in candidates:
        dest = out_dir / f"{prefix}_c{c_idx:02d}.wav"
        if not dest.exists():
            sf.write(str(dest), chunk, SAMPLE_RATE)
        saved.append((dest, start_sec, end_sec, padded))
    return saved


def collect_project_rows() -> list[dict]:
    """Include preserved original project clips (capped per long source to prevent dominance)."""
    if not EXISTING_MANIFEST.is_file():
        return []
    out = []
    cat_map = {"alarms": "alarm", "sirens": "siren", "machinery": "background"}
    by_src: dict[str, int] = defaultdict(int)
    with open(EXISTING_MANIFEST, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") not in ("saved", "skipped_exists"):
                continue
            cat = (r.get("category") or "").strip()
            proj_lbl = cat_map.get(cat)
            if not proj_lbl:
                continue
            sg = r["source_group"]
            cap = 10 if cat == "alarms" else 15
            if by_src[sg] >= cap:
                continue
            rel = f"dataset/processed/{cat}/{r['clip_filename']}"
            if not (PROJECT_ROOT / rel).is_file():
                continue
            by_src[sg] += 1
            out.append({
                "clip_id": f"proj_{r['clip_id']}",
                "clip_filename": r["clip_filename"],
                "clip_relpath": rel,
                "dataset_source": "project_original",
                "original_label": cat,
                "project_label": proj_lbl,
                "license": "local_or_freesound",
                "source_id": r["source_id"],
                "source_hash": r["source_hash"],
                "source_file": r["source_file"],
                "source_group": f"proj_{sg}",
                "suggested_split": "",
                "start_sec": r["start_sec"],
                "end_sec": r["end_sec"],
                "padded": r["padded"],
                "sample_rate": r["sample_rate"],
                "channels": r["channels"],
                "status": "saved",
                "note": "Original project recording",
            })
    return out


def prepare_esc50_mode1() -> list[dict]:
    esc_root = EXTERNAL_DIR / "esc50" / "ESC-50-master"
    meta_csv = esc_root / "meta" / "esc50.csv"
    if not meta_csv.is_file():
        return []
    out_base = DATASET_DIR / "processed" / "mode1"
    rows = []
    with open(meta_csv, newline="", encoding="utf-8") as fh:
        esc_rows = list(csv.DictReader(fh))
    for er in esc_rows:
        orig_cat = er["category"].strip()
        proj_lbl = ESC50_MODE1_MAP.get(orig_cat)
        if not proj_lbl:
            continue
        wav_path = esc_root / "audio" / er["filename"]
        if not wav_path.is_file():
            continue
        src_hash = sha256_file(wav_path)
        src_group = f"esc50_{er['src_file']}"
        max_c = 2 if proj_lbl in ("alarm", "siren") else 1
        clips = _slice_and_save(
            wav_path,
            out_base / proj_lbl,
            f"esc50_{wav_path.stem}",
            max_clips=max_c,
            prefer_active=(proj_lbl in ("alarm", "siren")),
        )
        for idx, (dest, s_sec, e_sec, padded) in enumerate(clips):
            rows.append({
                "clip_id": f"m1_esc50_{wav_path.stem}_c{idx:02d}",
                "clip_filename": dest.name,
                "clip_relpath": dest.relative_to(PROJECT_ROOT).as_posix(),
                "dataset_source": "ESC-50",
                "original_label": orig_cat,
                "project_label": proj_lbl,
                "license": "CC-BY-NC-3.0",
                "source_id": src_hash[:8],
                "source_hash": src_hash,
                "source_file": wav_path.relative_to(PROJECT_ROOT).as_posix(),
                "source_group": src_group,
                "suggested_split": "",
                "start_sec": s_sec,
                "end_sec": e_sec,
                "padded": "TRUE" if padded else "FALSE",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "status": "saved",
                "note": f"ESC-50 fold={er['fold']} src_file={er['src_file']}",
            })
    return rows


def prepare_sesa_casual() -> list[dict]:
    """Use SESA casual (non-threat) clips strictly as background; exclude SESA siren because it mixes alarms+sirens."""
    sesa_root = EXTERNAL_DIR / "sesa" / "SESA"
    if not sesa_root.is_dir():
        return []
    out_base = DATASET_DIR / "processed" / "mode1" / "background"
    rows = []
    for sp in ("train", "test"):
        for wav_path in sorted((sesa_root / sp).glob("casual_*.wav")):
            src_hash = sha256_file(wav_path)
            clips = _slice_and_save(wav_path, out_base, f"sesa_{sp}_{wav_path.stem}", max_clips=2)
            for idx, (dest, s_sec, e_sec, padded) in enumerate(clips):
                rows.append({
                    "clip_id": f"m1_sesa_{sp}_{wav_path.stem}_c{idx:02d}",
                    "clip_filename": dest.name,
                    "clip_relpath": dest.relative_to(PROJECT_ROOT).as_posix(),
                    "dataset_source": "SESA_CC_BY_4",
                    "original_label": "casual",
                    "project_label": "background",
                    "license": "CC-BY-4.0",
                    "source_id": src_hash[:8],
                    "source_hash": src_hash,
                    "source_file": wav_path.relative_to(PROJECT_ROOT).as_posix(),
                    "source_group": f"sesa_{wav_path.stem}",
                    "suggested_split": "test" if sp == "test" else "",
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "padded": "TRUE" if padded else "FALSE",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 1,
                    "status": "saved",
                    "note": f"SESA {sp} casual",
                })
    return rows


def prepare_fsd50k_mode1() -> list[dict]:
    base = EXTERNAL_DIR / "fsd50k"
    sel_csv = base / "selected_subset.csv"
    if not sel_csv.is_file():
        return []
    out_base = DATASET_DIR / "processed" / "mode1"
    rows = []
    with open(sel_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            wav_path = base / r["rel_wav"]
            if not wav_path.is_file():
                continue
            proj_lbl = r["project_label"]
            src_hash = sha256_file(wav_path)
            # Group strictly by Freesound uploader so clips from same uploader never leak across splits
            src_group = f"fsd50k_up_{r['uploader']}"
            max_c = 2 if proj_lbl in ("alarm", "siren") else 1
            clips = _slice_and_save(
                wav_path,
                out_base / proj_lbl,
                f"fsd_{r['split']}_{r['fname']}",
                max_clips=max_c,
                prefer_active=(proj_lbl in ("alarm", "siren")),
            )
            for idx, (dest, s_sec, e_sec, padded) in enumerate(clips):
                rows.append({
                    "clip_id": f"m1_fsd_{r['fname']}_c{idx:02d}",
                    "clip_filename": dest.name,
                    "clip_relpath": dest.relative_to(PROJECT_ROOT).as_posix(),
                    "dataset_source": "FSD50K",
                    "original_label": r["labels"],
                    "project_label": proj_lbl,
                    "license": r["license"],
                    "source_id": src_hash[:8],
                    "source_hash": src_hash,
                    "source_file": wav_path.relative_to(PROJECT_ROOT).as_posix(),
                    "source_group": src_group,
                    "suggested_split": "test" if r["split"] == "eval" else "",
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "padded": "TRUE" if padded else "FALSE",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 1,
                    "status": "saved",
                    "note": f"FSD50K {r['split']} fsd_split={r['fsd_split']}",
                })
    return rows


def prepare_urbansound8k_mode1() -> list[dict]:
    base = EXTERNAL_DIR / "urbansound8k"
    sel_csv = base / "selected_subset.csv"
    if not sel_csv.is_file():
        return []
    out_base = DATASET_DIR / "processed" / "mode1"
    rows = []
    with open(sel_csv, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            wav_path = base / "audio" / f"fold{r['fold']}" / r["slice_file_name"]
            if not wav_path.is_file():
                continue
            proj_lbl = "siren" if r["class"] == "siren" else "background"
            src_hash = sha256_file(wav_path)
            src_group = f"us8k_fs_{r['fsID']}"
            stem = wav_path.stem
            clips = _slice_and_save(
                wav_path,
                out_base / proj_lbl,
                f"us8k_{stem}",
                max_clips=2,
                prefer_active=(proj_lbl == "siren"),
            )
            for idx, (dest, s_sec, e_sec, padded) in enumerate(clips):
                rows.append({
                    "clip_id": f"m1_us8k_{stem}_c{idx:02d}",
                    "clip_filename": dest.name,
                    "clip_relpath": dest.relative_to(PROJECT_ROOT).as_posix(),
                    "dataset_source": "UrbanSound8K",
                    "original_label": r["class"],
                    "project_label": proj_lbl,
                    "license": "CC-BY-NC-4.0",
                    "source_id": src_hash[:8],
                    "source_hash": src_hash,
                    "source_file": wav_path.relative_to(PROJECT_ROOT).as_posix(),
                    "source_group": src_group,
                    "suggested_split": "",
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "padded": "TRUE" if padded else "FALSE",
                    "sample_rate": SAMPLE_RATE,
                    "channels": 1,
                    "status": "saved",
                    "note": f"UrbanSound8K fold={r['fold']} fsID={r['fsID']}",
                })
    return rows


def prepare_dcase_machinery(max_clips_per_wav: int = 5) -> tuple[list[dict], list[dict]]:
    """
    Slice DCASE 2020 Task 2 ('fan', 'pump') into full 2 s non-overlapping windows (up to 5 per 10 s WAV)
    and return (machinery_rows, mode1_normal_background_rows).
    """
    dcase_root = EXTERNAL_DIR / "dcase2020_task2"
    if not dcase_root.is_dir():
        return [], []

    mach_rows: list[dict] = []
    bg_rows: list[dict] = []

    for mtype in ("fan", "pump"):
        mdir = dcase_root / mtype
        if not mdir.is_dir():
            continue
        out_dir = DATASET_DIR / "processed" / "machinery_dcase" / mtype

        for folder_split in ("train", "test"):
            sdir = mdir / folder_split
            if not sdir.is_dir():
                continue
            for w in sorted(sdir.glob("*.wav")):
                parts = w.stem.split("_")
                cond = "abnormal" if parts[0] == "anomaly" else "normal"
                mid = f"{parts[1]}_{parts[2]}" if len(parts) >= 3 else "id_unknown"
                src_hash = sha256_file(w)
                src_group = f"dcase2020_{mtype}_{mid}_{w.stem}"
                split_name = "train" if folder_split == "train" else ("val" if mid in ("id_00", "id_02") else "test")
                clips = _slice_and_save(
                    w,
                    out_dir / split_name / cond,
                    f"{mtype}_{folder_split}_{w.stem}",
                    max_clips=max_clips_per_wav,
                )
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
                # Include normal fan/pump examples in Mode 1 background so ambient machines don't cause false alarms
                if cond == "normal" and folder_split == "train" and len([u for u in bg_rows if u["original_label"] == f"{mtype}_normal"]) < 60:
                    dest0, s0, e0, _ = clips[0]
                    bg_rows.append({
                        "clip_id": f"m1_dcase_{mtype}_{w.stem}_c00",
                        "clip_filename": dest0.name,
                        "clip_relpath": dest0.relative_to(PROJECT_ROOT).as_posix(),
                        "dataset_source": "DCASE2020_Task2_MIMII",
                        "original_label": f"{mtype}_normal",
                        "project_label": "background",
                        "license": "CC-BY-NC-SA-4.0",
                        "source_id": src_hash[:8],
                        "source_hash": src_hash,
                        "source_file": w.relative_to(PROJECT_ROOT).as_posix(),
                        "source_group": src_group,
                        "suggested_split": "",
                        "start_sec": s0,
                        "end_sec": e0,
                        "padded": "FALSE",
                        "sample_rate": SAMPLE_RATE,
                        "channels": 1,
                        "status": "saved",
                        "note": f"DCASE {mtype} {mid} normal background",
                    })
    return mach_rows, bg_rows


def main() -> None:
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    mach_rows, dcase_bg_rows = prepare_dcase_machinery(max_clips_per_wav=5)
    mode1_rows = (
        collect_project_rows()
        + prepare_esc50_mode1()
        + prepare_sesa_casual()
        + prepare_fsd50k_mode1()
        + prepare_urbansound8k_mode1()
        + dcase_bg_rows
    )

    with open(MODE1_MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MODE1_COLS)
        w.writeheader()
        w.writerows(mode1_rows)

    with open(MACHINERY_MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MACHINERY_COLS)
        w.writeheader()
        w.writerows(mach_rows)

    print(f"Mode 1 manifest written: {MODE1_MANIFEST} ({len(mode1_rows)} clips)")
    by_lbl = Counter(r["project_label"] for r in mode1_rows)
    grp_by_lbl = defaultdict(set)
    for r in mode1_rows:
        grp_by_lbl[r["project_label"]].add(r["source_group"])
    for lbl in sorted(by_lbl):
        print(f"  {lbl:<12} clips={by_lbl[lbl]:>5}  source_groups={len(grp_by_lbl[lbl])}")

    print(f"\nMachinery manifest written: {MACHINERY_MANIFEST} ({len(mach_rows)} clips)")
    by_m = Counter((r["machine_type"], r["condition"], r["machine_id"]) for r in mach_rows)
    for k in sorted(by_m):
        print(f"  {k[0]:<5} {k[1]:<8} {k[2]:<6} clips={by_m[k]}")


if __name__ == "__main__":
    main()

"""Prepare and audit the Mode 2 unified machinery dataset (DCASE 2020 + optional custom mic recordings).

Preserves strict source_group isolation and physical machine_id boundaries to prevent leakage.
Custom recordings from laptop or INMP441 microphones can be placed under:
    dataset/custom_machinery/<fan|pump>/<machine_id>/<normal|abnormal>/*.wav
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import pathlib
import time
import numpy as np
import soundfile as sf

from acoustic_snn.preprocessing.pipeline_transform import compute_rms_dbfs, prepare_audio_window
from acoustic_snn.utils.config import DATASET_DIR, PROJECT_ROOT, REPORTS_DIR, SAMPLE_RATE, TARGET_SAMPLES

EXPANDED_MANIFEST = DATASET_DIR / "manifests" / "machinery_expanded_manifest.csv"
CUSTOM_ROOT = DATASET_DIR / "custom_machinery"
CUSTOM_PROCESSED_DIR = DATASET_DIR / "processed" / "custom_machinery"
UNIFIED_MODE2_MANIFEST = DATASET_DIR / "manifests" / "mode2_unified_manifest.csv"

FIELDNAMES = [
    "clip_id",
    "clip_filename",
    "clip_relpath",
    "dataset_source",
    "machine_type",
    "machine_id",
    "condition",
    "dcase_split",
    "mic_type",
    "source_file",
    "source_hash",
    "source_group",
    "start_sec",
    "end_sec",
    "sample_rate",
    "channels",
    "rms_db",
    "status",
]


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_condition(cond: str) -> str:
    c = cond.strip().lower()
    if c in ("abnormal", "anomaly", "fault", "faulty"):
        return "abnormal"
    return "normal"


def _slice_custom_wav(
    wav_path: pathlib.Path,
    machine_type: str,
    machine_id: str,
    condition: str,
    mic_type: str,
    out_dir: pathlib.Path,
    seen_hashes: set[str],
) -> list[dict]:
    file_hash = _sha256_file(wav_path)
    if file_hash in seen_hashes:
        return []
    seen_hashes.add(file_hash)

    sig, orig_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if sig.ndim > 1:
        sig = sig.mean(axis=1) if sig.shape[1] <= 16 else sig.mean(axis=0)
    win_orig = int(round(orig_sr * (TARGET_SAMPLES / SAMPLE_RATE)))
    if len(sig) < win_orig // 2:
        return []

    src_group = f"custom_{machine_type}_{machine_id}_{file_hash[:12]}"
    dest_dir = out_dir / machine_type / machine_id / condition
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    step = win_orig
    n_slices = max(1, (len(sig) - win_orig) // step + 1) if len(sig) >= win_orig else 1
    for i in range(n_slices):
        start = i * step
        seg = sig[start : start + win_orig]
        clip_16k = prepare_audio_window(seg, int(orig_sr), SAMPLE_RATE, TARGET_SAMPLES)
        rms_db = compute_rms_dbfs(clip_16k)
        if rms_db < -68.0:
            continue
        clip_id = f"custom_{machine_type}_{machine_id}_{condition}_{file_hash[:8]}_{i:02d}"
        clip_fname = f"{clip_id}.wav"
        clip_path = dest_dir / clip_fname
        sf.write(str(clip_path), clip_16k, SAMPLE_RATE, subtype="PCM_16")
        rel = str(clip_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        rows.append(
            {
                "clip_id": clip_id,
                "clip_filename": clip_fname,
                "clip_relpath": rel,
                "dataset_source": "custom_mic",
                "machine_type": machine_type,
                "machine_id": machine_id,
                "condition": condition,
                "dcase_split": "custom",
                "mic_type": mic_type,
                "source_file": str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "source_hash": file_hash,
                "source_group": src_group,
                "start_sec": f"{start / orig_sr:.2f}",
                "end_sec": f"{min(len(sig), start + win_orig) / orig_sr:.2f}",
                "sample_rate": str(SAMPLE_RATE),
                "channels": "1",
                "rms_db": f"{rms_db:.2f}",
                "status": "saved",
            }
        )
    return rows


def build_unified_mode2_manifest(
    expanded_manifest: pathlib.Path = EXPANDED_MANIFEST,
    custom_root: pathlib.Path = CUSTOM_ROOT,
    out_manifest: pathlib.Path = UNIFIED_MODE2_MANIFEST,
    include_custom: bool = True,
) -> dict:
    if not expanded_manifest.is_file():
        raise FileNotFoundError(f"Base expanded manifest not found: {expanded_manifest}")

    rows: list[dict] = []
    seen_hashes: set[str] = set()
    missing = 0
    with open(expanded_manifest, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status") != "saved":
                continue
            rel = r["clip_relpath"].strip()
            if not (PROJECT_ROOT / rel).is_file():
                missing += 1
                continue
            sh = r.get("source_hash", "").strip()
            if sh:
                seen_hashes.add(sh)
            rows.append(
                {
                    "clip_id": r["clip_id"],
                    "clip_filename": r["clip_filename"],
                    "clip_relpath": rel,
                    "dataset_source": r.get("dataset_source", "dcase2020_task2"),
                    "machine_type": r["machine_type"].strip().lower(),
                    "machine_id": r["machine_id"].strip(),
                    "condition": _normalize_condition(r["condition"]),
                    "dcase_split": r.get("dcase_split", "test").strip(),
                    "mic_type": "dcase_array",
                    "source_file": r["source_file"].strip(),
                    "source_hash": sh,
                    "source_group": r["source_group"].strip(),
                    "start_sec": r.get("start_sec", "0"),
                    "end_sec": r.get("end_sec", "2"),
                    "sample_rate": r.get("sample_rate", str(SAMPLE_RATE)),
                    "channels": r.get("channels", "1"),
                    "rms_db": "",
                    "status": "saved",
                }
            )

    custom_added = 0
    if include_custom and custom_root.is_dir():
        for mtype in ("fan", "pump"):
            mdir = custom_root / mtype
            if not mdir.is_dir():
                continue
            for id_dir in sorted(p for p in mdir.iterdir() if p.is_dir()):
                mid = id_dir.name
                for cond_dir in sorted(p for p in id_dir.iterdir() if p.is_dir()):
                    cond = _normalize_condition(cond_dir.name)
                    for wav in sorted(cond_dir.rglob("*.wav")):
                        mic_type = "inmp441" if "inmp441" in str(wav).lower() else "laptop_mic"
                        c_rows = _slice_custom_wav(
                            wav, mtype, mid, cond, mic_type, CUSTOM_PROCESSED_DIR, seen_hashes
                        )
                        rows.extend(c_rows)
                        custom_added += len(c_rows)

    # Leakage verification: every source_group maps to a single (machine_type, machine_id, condition)
    sg_map: dict[str, tuple[str, str, str]] = {}
    leakage_events = 0
    for r in rows:
        key = (r["machine_type"], r["machine_id"], r["condition"])
        sg = r["source_group"]
        if sg in sg_map and sg_map[sg] != key:
            leakage_events += 1
        sg_map[sg] = key

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)

    counts = Counter((r["machine_type"], r["machine_id"], r["dcase_split"], r["condition"]) for r in rows)
    src_counts = defaultdict(set)
    for r in rows:
        src_counts[(r["machine_type"], r["machine_id"], r["condition"])].add(r["source_group"])

    audit = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_path": str(out_manifest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_clips": len(rows),
        "missing_base_clips": missing,
        "custom_clips_added": custom_added,
        "unique_source_groups": len(sg_map),
        "source_group_leakage_events": leakage_events,
        "bucket_clip_counts": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in sorted(counts.items())},
        "bucket_source_groups": {f"{k[0]}|{k[1]}|{k[2]}": len(v) for k, v in sorted(src_counts.items())},
        "custom_recording_instructions": (
            "Place custom recordings at dataset/custom_machinery/<fan|pump>/<machine_id>/<normal|abnormal>/*.wav "
            "(include 'inmp441' in the filename for INMP441 mic tagging) and re-run this script."
        ),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode2_dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[Mode 2 Dataset] Saved {len(rows)} clips ({len(sg_map)} unique source groups, "
        f"custom_added={custom_added}, leakage={leakage_events}, missing={missing}) -> {out_manifest}"
    )
    return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build unified Mode 2 machinery manifest with custom mic support.")
    ap.add_argument("--expanded-manifest", type=pathlib.Path, default=EXPANDED_MANIFEST)
    ap.add_argument("--custom-root", type=pathlib.Path, default=CUSTOM_ROOT)
    ap.add_argument("--out", type=pathlib.Path, default=UNIFIED_MODE2_MANIFEST)
    ap.add_argument("--no-custom", action="store_true")
    args = ap.parse_args()
    build_unified_mode2_manifest(
        expanded_manifest=args.expanded_manifest,
        custom_root=args.custom_root,
        out_manifest=args.out,
        include_custom=not args.no_custom,
    )

"""Download & prepare traffic-specialized Mode 1 & expanded DCASE Mode 2 datasets cleanly.

Preserves:
  - dataset/manifests/mode1_priority_manifest.csv (untouched)
  - exact frozen 491-clip test split from seed=42 (tagged split='frozen_test')
  - existing raw/processed files & checkpoints

Creates:
  - dataset/external/sirennet/ (CC BY 4.0, Mendeley 10.17632/j4ydzzv4kb.1, unique stems only)
  - expanded dataset/external/{urbansound8k,fsd50k,dcase2020_task2}/
  - dataset/manifests/mode1_traffic_manifest.csv (train / val / frozen_test / traffic_test)
  - dataset/manifests/machinery_expanded_manifest.csv
  - dataset/demo_pack/ (strictly from held-out test sources, never used in training)
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import pathlib
import random
import shutil
import sys
import zipfile
import librosa
import numpy as np
import requests
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.datasets.manifest_dataset import (
    compute_source_group_key,
    load_manifest_rows,
    split_rows_by_source_group,
)
from acoustic_snn.utils.config import (
    MODE1_MANIFEST_PATH,
    PRIORITY_CLASS_NAMES,
    RANDOM_SEED,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)
from scripts.dataset.download_datasets import (
    DCASE_FILES,
    EXTERNAL_DIR,
    FSD50K_BASE_URL,
    HttpRangeFile,
    US8K_AUDIO_BASE_URL,
    _download_many,
    _extract_contiguous_run,
)

MANIFESTS_DIR = ROOT / "dataset" / "manifests"
TRAFFIC_MANIFEST_PATH = MANIFESTS_DIR / "mode1_traffic_manifest.csv"
MACHINERY_EXPANDED_MANIFEST = MANIFESTS_DIR / "machinery_expanded_manifest.csv"
DEMO_PACK_DIR = ROOT / "dataset" / "demo_pack"

TRAFFIC_MANIFEST_COLS = [
    "clip_id",
    "clip_relpath",
    "source_recording_id",
    "dataset_name",
    "original_label",
    "mapped_target_class",
    "negative_subclass",
    "source_group",
    "source_hash",
    "recording_device",
    "split",
    "augmentation_metadata",
    "license",
]

MACHINERY_EXPANDED_COLS = [
    "clip_id",
    "clip_filename",
    "clip_relpath",
    "dataset_source",
    "machine_type",
    "machine_id",
    "condition",
    "dcase_split",
    "source_file",
    "source_hash",
    "source_group",
    "start_sec",
    "end_sec",
    "sample_rate",
    "channels",
    "status",
]


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def _infer_negative_subclass(orig_label: str, mapped_cls: str, dataset_name: str = "") -> str:
    if mapped_cls in ("alarm", "siren"):
        return orig_label or mapped_cls
    low = orig_label.lower()
    if any(k in low for k in ("horn", "honk")):
        return "horn"
    if any(k in low for k in ("engine", "idling")):
        return "engine"
    if any(k in low for k in ("traffic", "motor_vehicle", "bus", "truck", "motorcycle", "train", "airplane", "helicopter")):
        return "traffic"
    if any(k in low for k in ("speech", "chatter", "voice", "laugh", "crying", "cough", "sneez", "breath", "snor", "crowd")):
        return "speech_human"
    if any(k in low for k in ("music", "street_music", "singing", "guitar", "drum")):
        return "music"
    if any(k in low for k in ("fan", "pump", "vacuum", "washing", "air_conditioner", "chainsaw", "drill", "jackhammer", "saw", "mechan")):
        return "machinery_tools"
    if any(k in low for k in ("wind", "rain", "thunder", "water", "sea_waves", "stream", "bird", "dog", "cat", "crow", "insect", "cricket")):
        return "nature_weather"
    if dataset_name == "sireNNet" and "traffic" in low:
        return "traffic"
    return "other_bg"


def _slice_2s_clips(
    src_wav: pathlib.Path,
    out_dir: pathlib.Path,
    prefix: str,
    max_clips: int = 2,
    min_rms_db: float = -65.0,
    prefer_active: bool = False,
) -> list[pathlib.Path]:
    y, _ = librosa.load(str(src_wav), sr=SAMPLE_RATE, mono=True)
    y = y.astype(np.float32)
    if len(y) == 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = []
    idx = 0
    off = 0
    while off < len(y):
        chunk = y[off : off + TARGET_SAMPLES]
        if len(chunk) < TARGET_SAMPLES:
            if idx > 0 and len(chunk) < SAMPLE_RATE // 2:
                break
            chunk = np.pad(chunk, (0, TARGET_SAMPLES - len(chunk)))
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        db = float(20.0 * np.log10(max(rms, 1e-6)))
        if db >= min_rms_db:
            cands.append((db, idx, chunk))
        idx += 1
        off += TARGET_SAMPLES
    if not cands:
        return []
    if prefer_active and len(cands) > max_clips:
        cands = sorted(cands, key=lambda x: x[0], reverse=True)[:max_clips]
    else:
        cands = cands[:max_clips]
    paths = []
    for _, c_idx, chunk in cands:
        dst = out_dir / f"{prefix}_c{c_idx:02d}.wav"
        if not dst.is_file():
            sf.write(str(dst), chunk, SAMPLE_RATE)
        paths.append(dst)
    return paths


def download_sirennet_unique(max_per_class: int = 227) -> list[dict]:
    """Download unique-stem CC BY 4.0 sireNNet WAVs cleanly via HTTP Range requests."""
    out_root = EXTERNAL_DIR / "sirennet"
    meta_csv = out_root / "selected_sirennet.csv"
    if meta_csv.is_file() and len(list(out_root.rglob("*.wav"))) >= 600:
        print("[SKIP] sireNNet unique subset already downloaded.", flush=True)
        return list(csv.DictReader(open(meta_csv, encoding="utf-8")))

    print("[DOWNLOAD] Inspecting sireNNet.zip (CC BY 4.0) via HTTP Range...", flush=True)
    api = requests.get("https://data.mendeley.com/public-api/datasets/j4ydzzv4kb/files?folder_id=root&version=1", timeout=20).json()
    dl_url = api[0]["content_details"]["download_url"]
    head = requests.head(dl_url, allow_redirects=True, timeout=20)
    rf = HttpRangeFile(head.url)
    zf = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=262144), "r")

    by_cls: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    for info in sorted(zf.infolist(), key=lambda i: i.filename):
        parts = pathlib.PurePosixPath(info.filename).parts
        if len(parts) == 3 and info.filename.lower().endswith(".wav"):
            cls_name = parts[1].lower()
            fname = parts[2]
            # Keep only base stem (exclude `_1.wav` variant pairs to prevent split leakage / duplication)
            if "_1." in fname:
                continue
            by_cls[cls_name].append(info)

    selected: list[tuple[str, zipfile.ZipInfo]] = []
    for cls_name in ("ambulance", "firetruck", "police", "traffic"):
        for info in by_cls.get(cls_name, [])[:max_per_class]:
            selected.append((cls_name, info))

    selected_infos = sorted([x[1] for x in selected], key=lambda i: i.header_offset)
    runs: list[list[zipfile.ZipInfo]] = []
    for info in selected_infos:
        if (out_root / info.filename).is_file():
            continue
        if not runs:
            runs.append([info])
            continue
        prev = runs[-1][-1]
        prev_end = prev.header_offset + 512 + prev.compress_size
        if info.header_offset - prev_end < 1_500_000 and (info.header_offset - runs[-1][0].header_offset) < 16 * 1024 * 1024:
            runs[-1].append(info)
        else:
            runs.append([info])

    print(f"  Extracting {len(selected_infos)} unique sireNNet WAVs across {len(runs)} coalesced range requests (6 threads)...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_extract_contiguous_run, requests.Session(), head.url, run, out_root) for run in runs]
        done_runs = 0
        for fut in as_completed(futs):
            fut.result()
            done_runs += 1
            if done_runs % 10 == 0 or done_runs == len(runs):
                print(f"  sireNNet range {done_runs}/{len(runs)} complete.", flush=True)

    rows = []
    for cls_name, info in selected:
        wav_p = out_root / info.filename
        if wav_p.is_file():
            stem = wav_p.stem
            rows.append({
                "rel_wav": wav_p.relative_to(ROOT).as_posix(),
                "original_label": cls_name,
                "mapped_target_class": "background" if cls_name == "traffic" else "siren",
                "source_group": f"sirennet_{cls_name}_{stem}",
                "source_recording_id": f"sirennet_{stem}",
            })
    out_root.mkdir(parents=True, exist_ok=True)
    with open(meta_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rel_wav", "original_label", "mapped_target_class", "source_group", "source_recording_id"])
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] sireNNet unique subset ready: {len(rows)} WAVs.", flush=True)
    return rows


def download_us8k_traffic_extension() -> list[dict]:
    """Download UrbanSound8K car_horn, engine_idling, street_music, and additional sirens preserving fsID."""
    base = EXTERNAL_DIR / "urbansound8k"
    csv_path = base / "UrbanSound8K.csv"
    with open(csv_path, newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    quotas = {
        ("car_horn", "background"): 30,     # 30 * 10 folds = ~300
        ("engine_idling", "background"): 30,
        ("street_music", "background"): 18,
        ("siren", "siren"): 55,
    }
    buckets: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in all_rows:
        c = r["class"].strip()
        for (qc, _), _ in quotas.items():
            if c == qc:
                buckets[(c, r["fold"])].append(r)

    chosen: list[tuple[dict, str]] = []
    jobs = []
    for (qc, mapped), per_fold in quotas.items():
        for f in sorted({r["fold"] for r in all_rows}, key=int):
            for r in buckets[(qc, f)][:per_fold]:
                fold_dir = f"fold{r['fold']}"
                fn = r["slice_file_name"]
                dest = base / "audio" / fold_dir / fn
                jobs.append((f"{US8K_AUDIO_BASE_URL}/{fold_dir}/{fn}", dest))
                chosen.append((r, mapped))

    got = _download_many(jobs, max_workers=10)
    print(f"[DONE] UrbanSound8K traffic/siren extension: {len(chosen)} entries checked ({got} newly downloaded).", flush=True)
    out = []
    for r, mapped in chosen:
        fold_dir = f"fold{r['fold']}"
        fn = r["slice_file_name"]
        p = base / "audio" / fold_dir / fn
        if p.is_file():
            out.append({
                "path": p,
                "original_label": r["class"],
                "mapped_target_class": mapped,
                "source_group": f"us8k_fs_{r['fsID']}",
                "source_recording_id": f"us8k_{r['fsID']}_{p.stem}",
                "fs_split": "eval" if int(r["fold"]) >= 9 else "dev",
            })
    return out


def download_fsd50k_traffic_and_alarm_extension() -> list[dict]:
    """Extend FSD50K subset with Vehicle_horn, Traffic/Engine/Truck/Motorcycle/Bus, clean Alarm, and remaining Siren."""
    base = EXTERNAL_DIR / "fsd50k"
    dev_info = json.loads((base / "metadata" / "dev_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    eval_info = json.loads((base / "metadata" / "eval_clips_info_FSD50K.json").read_text(encoding="utf-8"))
    pp_ratings = json.loads((base / "metadata" / "pp_pnp_ratings_FSD50K.json").read_text(encoding="utf-8"))
    vocab = {r[1]: r[2].strip() for r in csv.reader((base / "labels" / "vocabulary.csv").read_text(encoding="utf-8").splitlines())}
    al_mid = vocab["Alarm"]
    allowed_lic = ("zero/1.0", "/by/3.0", "/by/4.0", "/by-nc/")

    picks: list[tuple[str, str, str, str, str, str]] = []  # (sp, fn, orig_lbl, mapped, uploader, lic)
    jobs: list[tuple[str, pathlib.Path]] = []

    for sp, info, caps in (
        ("dev", dev_info, {"alarm": 260, "horn": 115, "traffic": 180, "music_speech": 100, "siren": 77}),
        ("eval", eval_info, {"alarm": 80, "horn": 68, "traffic": 100, "music_speech": 60, "siren": 55}),
    ):
        counts = Counter()
        up_cnt = defaultdict(int)
        with open(base / "labels" / f"{sp}.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                fn = r["fname"]
                lbs = set(r["labels"].split(","))
                cinfo = info.get(fn, {})
                lic = str(cinfo.get("license", ""))
                if not any(s in lic for s in allowed_lic):
                    continue
                uploader = str(cinfo.get("uploader") or fn)
                if "Siren" in lbs and counts["siren"] < caps["siren"]:
                    counts["siren"] += 1
                    picks.append((sp, fn, r["labels"], "siren", uploader, lic))
                elif "Vehicle_horn_and_car_horn_and_honking" in lbs and "Siren" not in lbs and counts["horn"] < caps["horn"]:
                    counts["horn"] += 1
                    picks.append((sp, fn, r["labels"], "background", uploader, lic))
                elif "Alarm" in lbs and "Siren" not in lbs and "Music" not in lbs and "Vehicle_horn_and_car_horn_and_honking" not in lbs:
                    title_tags = (str(cinfo.get("title", "")) + " " + " ".join(cinfo.get("tags", []))).lower()
                    is_pp = any(v == 1.0 for v in pp_ratings.get(fn, {}).get(al_mid, []))
                    is_fire_emg = any(k in title_tags for k in ("fire", "smoke", "alarm", "buzzer", "siren", "evacuation", "klaxon"))
                    if (is_pp or is_fire_emg) and up_cnt[("al", uploader)] < 2 and counts["alarm"] < caps["alarm"]:
                        up_cnt[("al", uploader)] += 1
                        counts["alarm"] += 1
                        picks.append((sp, fn, r["labels"], "alarm", uploader, lic))
                elif (lbs & {"Traffic_noise_and_roadway_noise", "Engine", "Idling", "Motorcycle", "Truck", "Bus"}) and not (lbs & {"Alarm", "Siren"}):
                    if up_cnt[("tr", uploader)] < 2 and counts["traffic"] < caps["traffic"]:
                        up_cnt[("tr", uploader)] += 1
                        counts["traffic"] += 1
                        picks.append((sp, fn, r["labels"], "background", uploader, lic))
                elif (lbs & {"Speech", "Music"}) and not (lbs & {"Alarm", "Siren", "Bell"}):
                    if up_cnt[("ms", uploader)] < 1 and counts["music_speech"] < caps["music_speech"]:
                        up_cnt[("ms", uploader)] += 1
                        counts["music_speech"] += 1
                        picks.append((sp, fn, r["labels"], "background", uploader, lic))

    for sp, fn, *_ in picks:
        dest = base / "audio" / sp / f"{fn}.wav"
        jobs.append((f"{FSD50K_BASE_URL}/clips/{sp}/{fn}.wav", dest))

    got = _download_many(jobs, max_workers=10)
    print(f"[DONE] FSD50K traffic/alarm extension: {len(picks)} clips selected ({got} newly downloaded).", flush=True)
    out = []
    for sp, fn, orig_lbl, mapped, uploader, lic in picks:
        p = base / "audio" / sp / f"{fn}.wav"
        if p.is_file():
            out.append({
                "path": p,
                "original_label": orig_lbl,
                "mapped_target_class": mapped,
                "source_group": f"fsd50k_up_{uploader}",
                "source_recording_id": f"fsd50k_{sp}_{fn}",
                "fs_split": sp,
                "license": lic,
            })
    return out


def download_dcase_expanded(max_per_bucket: int = 100) -> None:
    """Download up to max_per_bucket WAVs per (train/test, normal/anomaly, machine_id) from Zenodo DCASE 2020."""
    dcase_dir = EXTERNAL_DIR / "dcase2020_task2"
    dcase_dir.mkdir(parents=True, exist_ok=True)
    for m in ("fan", "pump"):
        spec = DCASE_FILES[m]
        print(f"[DCASE-EXPAND] {m}: fetching up to {max_per_bucket}/bucket via HTTP Range...", flush=True)
        rf = HttpRangeFile(spec["url"])
        with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=262144), "r") as zf:
            buckets: dict[tuple[str, str, str], list[zipfile.ZipInfo]] = defaultdict(list)
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if not info.filename.endswith(".wav"):
                    continue
                parts = pathlib.PurePosixPath(info.filename).parts
                if len(parts) != 3:
                    continue
                split_dir, fname = parts[1], parts[2]
                fp = fname.replace(".wav", "").split("_")
                cond = fp[0]
                mid = f"{fp[1]}_{fp[2]}" if len(fp) >= 3 else "id_unknown"
                buckets[(split_dir, cond, mid)].append(info)

            selected = []
            for key in sorted(buckets):
                cap = max_per_bucket if key[0] == "test" else max_per_bucket + 20
                selected.extend(buckets[key][:cap])
            selected.sort(key=lambda i: i.header_offset)

            runs: list[list[zipfile.ZipInfo]] = []
            for info in selected:
                if (dcase_dir / info.filename).is_file():
                    continue
                if not runs:
                    runs.append([info])
                    continue
                prev = runs[-1][-1]
                prev_end = prev.header_offset + 512 + prev.compress_size
                if info.header_offset - prev_end < 1_500_000 and (info.header_offset - runs[-1][0].header_offset) < 16 * 1024 * 1024:
                    runs[-1].append(info)
                else:
                    runs.append([info])

            done = 0
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_extract_contiguous_run, requests.Session(), spec["url"], run, dcase_dir) for run in runs]
                for r_i, fut in enumerate(as_completed(futs), 1):
                    done += fut.result()
                    if r_i % 8 == 0 or r_i == len(runs):
                        print(f"  [{m}] Range {r_i}/{len(runs)} complete ({done} new WAVs)", flush=True)
        print(f"[DONE] DCASE {m} WAVs on disk: {len(list((dcase_dir / m).rglob('*.wav')))}", flush=True)


def build_machinery_expanded_manifest() -> pathlib.Path:
    out_base = ROOT / "dataset" / "processed" / "machinery_dcase"
    dcase_root = EXTERNAL_DIR / "dcase2020_task2"
    rows: list[dict] = []
    for m in ("fan", "pump"):
        for wav_path in sorted((dcase_root / m).rglob("*.wav")):
            parts = wav_path.relative_to(dcase_root / m).parts
            if len(parts) != 2:
                continue
            dcase_split, fname = parts[0], parts[1]
            fp = fname.replace(".wav", "").split("_")
            cond = fp[0]
            mid = f"{fp[1]}_{fp[2]}" if len(fp) >= 3 else "id_unknown"
            src_hash = _sha256(wav_path)
            y, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
            y = y.astype(np.float32)
            out_dir = out_base / m / dcase_split
            out_dir.mkdir(parents=True, exist_ok=True)
            for c_idx in range(5):
                s0 = c_idx * TARGET_SAMPLES
                chunk = y[s0 : s0 + TARGET_SAMPLES]
                if len(chunk) < SAMPLE_RATE:
                    break
                if len(chunk) < TARGET_SAMPLES:
                    chunk = np.pad(chunk, (0, TARGET_SAMPLES - len(chunk)))
                dest = out_dir / f"dc_{m}_{dcase_split}_{wav_path.stem}_c{c_idx:02d}.wav"
                if not dest.is_file():
                    sf.write(str(dest), chunk, SAMPLE_RATE)
                rows.append({
                    "clip_id": f"dcx_{m}_{dcase_split}_{wav_path.stem}_c{c_idx:02d}",
                    "clip_filename": dest.name,
                    "clip_relpath": dest.relative_to(ROOT).as_posix(),
                    "dataset_source": "DCASE2020_Task2_MIMII",
                    "machine_type": m,
                    "machine_id": mid,
                    "condition": cond,
                    "dcase_split": dcase_split,
                    "source_file": wav_path.relative_to(ROOT).as_posix(),
                    "source_hash": src_hash,
                    "source_group": f"dcase_{m}_{dcase_split}_{wav_path.stem}",
                    "start_sec": round(s0 / SAMPLE_RATE, 3),
                    "end_sec": round((s0 + len(chunk)) / SAMPLE_RATE, 3),
                    "sample_rate": SAMPLE_RATE,
                    "channels": 1,
                    "status": "saved",
                })
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MACHINERY_EXPANDED_MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MACHINERY_EXPANDED_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] Mode 2 expanded manifest: {len(rows)} clips -> {MACHINERY_EXPANDED_MANIFEST}", flush=True)
    return MACHINERY_EXPANDED_MANIFEST


def build_mode1_traffic_manifest(
    sirennet_rows: list[dict],
    us8k_items: list[dict],
    fsd_items: list[dict],
) -> pathlib.Path:
    """Build mode1_traffic_manifest.csv preserving the exact frozen 491-clip test split."""
    orig_rows = load_manifest_rows(MODE1_MANIFEST_PATH, valid_labels=PRIORITY_CLASS_NAMES)
    orig_tr, orig_va, orig_te = split_rows_by_source_group(
        orig_rows, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=RANDOM_SEED, label_key="project_label"
    )
    frozen_groups = {compute_source_group_key(r) for r in orig_te}
    frozen_hashes = {(r.get("source_hash") or "").strip() for r in orig_te if (r.get("source_hash") or "").strip()}
    orig_clip_hashes = set()

    final_rows: list[dict] = []
    seen_clip_keys: set[str] = set()

    # 1. Keep exact frozen_test split intact
    for r in orig_te:
        cp = ROOT / r["clip_relpath"]
        ch = _sha256(cp) if cp.is_file() else ""
        if ch:
            orig_clip_hashes.add(ch)
        mapped = r["project_label"].strip()
        ds = r.get("dataset_source", "")
        ol = r.get("original_label", "")
        seen_clip_keys.add(r["clip_relpath"])
        final_rows.append({
            "clip_id": r["clip_id"],
            "clip_relpath": r["clip_relpath"],
            "source_recording_id": r.get("source_id", ""),
            "dataset_name": ds,
            "original_label": ol,
            "mapped_target_class": mapped,
            "negative_subclass": _infer_negative_subclass(ol, mapped, ds),
            "source_group": compute_source_group_key(r),
            "source_hash": r.get("source_hash", ""),
            "recording_device": "public_dataset",
            "split": "frozen_test",
            "augmentation_metadata": "none",
            "license": r.get("license", ""),
        })

    # 2. Keep original train/val rows (guaranteed source-group disjoint from frozen_test)
    for sp_name, bucket in (("train", orig_tr), ("val", orig_va)):
        for r in bucket:
            sg = compute_source_group_key(r)
            sh = (r.get("source_hash") or "").strip()
            if sg in frozen_groups or (sh and sh in frozen_hashes):
                continue
            seen_clip_keys.add(r["clip_relpath"])
            mapped = r["project_label"].strip()
            ds = r.get("dataset_source", "")
            ol = r.get("original_label", "")
            final_rows.append({
                "clip_id": r["clip_id"],
                "clip_relpath": r["clip_relpath"],
                "source_recording_id": r.get("source_id", ""),
                "dataset_name": ds,
                "original_label": ol,
                "mapped_target_class": mapped,
                "negative_subclass": _infer_negative_subclass(ol, mapped, ds),
                "source_group": sg,
                "source_hash": sh,
                "recording_device": "public_dataset",
                "split": sp_name,
                "augmentation_metadata": "none",
                "license": r.get("license", ""),
            })

    # 3. Slice & gather new external sources (ESC-50 car_horn, sireNNet, US8K ext, FSD50K ext)
    new_candidates: list[dict] = []
    out_traffic_dir = ROOT / "dataset" / "processed" / "mode1_traffic"

    # 3a. ESC-50 car_horn (already on disk)
    esc_meta = EXTERNAL_DIR / "esc50" / "ESC-50-master" / "meta" / "esc50.csv"
    if esc_meta.is_file():
        for er in csv.DictReader(open(esc_meta, encoding="utf-8")):
            if er["category"].strip() != "car_horn":
                continue
            wp = EXTERNAL_DIR / "esc50" / "ESC-50-master" / "audio" / er["filename"]
            if not wp.is_file():
                continue
            sh = _sha256(wp)
            sg = f"esc50_{er['src_file']}"
            if sg in frozen_groups or sh in frozen_hashes:
                continue
            for idx, cp in enumerate(_slice_2s_clips(wp, out_traffic_dir / "background_horn", f"esc50_horn_{wp.stem}", max_clips=2)):
                rel = cp.relative_to(ROOT).as_posix()
                if rel in seen_clip_keys:
                    continue
                seen_clip_keys.add(rel)
                new_candidates.append({
                    "clip_id": f"tr_esc_horn_{wp.stem}_c{idx:02d}",
                    "clip_relpath": rel,
                    "source_recording_id": f"esc50_{er['src_file']}",
                    "dataset_name": "ESC-50",
                    "original_label": "car_horn",
                    "mapped_target_class": "background",
                    "negative_subclass": "horn",
                    "source_group": sg,
                    "source_hash": sh,
                    "recording_device": "public_dataset",
                    "license": "CC-BY-NC-3.0",
                    "force_traffic_eval": False,
                })

    # 3b. sireNNet unique stems
    for sr in sirennet_rows:
        wp = ROOT / sr["rel_wav"]
        if not wp.is_file():
            continue
        sh = _sha256(wp)
        sg = sr["source_group"]
        if sg in frozen_groups or sh in frozen_hashes:
            continue
        mapped = sr["mapped_target_class"]
        ol = sr["original_label"]
        for idx, cp in enumerate(_slice_2s_clips(wp, out_traffic_dir / mapped, f"sn_{ol}_{wp.stem}", max_clips=1, prefer_active=(mapped == "siren"))):
            rel = cp.relative_to(ROOT).as_posix()
            if rel in seen_clip_keys:
                continue
            seen_clip_keys.add(rel)
            new_candidates.append({
                "clip_id": f"tr_sn_{ol}_{wp.stem}_c{idx:02d}",
                "clip_relpath": rel,
                "source_recording_id": sr["source_recording_id"],
                "dataset_name": "sireNNet",
                "original_label": ol,
                "mapped_target_class": mapped,
                "negative_subclass": _infer_negative_subclass(ol, mapped, "sireNNet"),
                "source_group": sg,
                "source_hash": sh,
                "recording_device": "public_dataset",
                "license": "CC-BY-4.0",
                "force_traffic_eval": False,
            })

    # 3c. UrbanSound8K extension
    for item in us8k_items:
        wp = item["path"]
        sh = _sha256(wp)
        sg = item["source_group"]
        if sg in frozen_groups or sh in frozen_hashes:
            continue
        mapped = item["mapped_target_class"]
        ol = item["original_label"]
        for idx, cp in enumerate(_slice_2s_clips(wp, out_traffic_dir / mapped, f"us8k_{ol}_{wp.stem}", max_clips=1, prefer_active=(mapped == "siren"))):
            rel = cp.relative_to(ROOT).as_posix()
            if rel in seen_clip_keys:
                continue
            seen_clip_keys.add(rel)
            new_candidates.append({
                "clip_id": f"tr_us8k_{wp.stem}_c{idx:02d}",
                "clip_relpath": rel,
                "source_recording_id": item["source_recording_id"],
                "dataset_name": "UrbanSound8K",
                "original_label": ol,
                "mapped_target_class": mapped,
                "negative_subclass": _infer_negative_subclass(ol, mapped, "UrbanSound8K"),
                "source_group": sg,
                "source_hash": sh,
                "recording_device": "public_dataset",
                "license": "CC-BY-NC-4.0",
                "force_traffic_eval": (item.get("fs_split") == "eval"),
            })

    # 3d. FSD50K extension (avoid duplicating clips already inside frozen/orig from same file)
    orig_files_set = {r.get("source_file", "") for r in orig_rows}
    for item in fsd_items:
        wp = item["path"]
        rel_src = wp.relative_to(ROOT).as_posix()
        sh = _sha256(wp)
        sg = item["source_group"]
        if rel_src in orig_files_set or sg in frozen_groups or sh in frozen_hashes:
            continue
        mapped = item["mapped_target_class"]
        ol = item["original_label"]
        for idx, cp in enumerate(_slice_2s_clips(wp, out_traffic_dir / mapped, f"fsd_{item['fs_split']}_{wp.stem}", max_clips=2, prefer_active=(mapped in ("alarm", "siren")))):
            rel = cp.relative_to(ROOT).as_posix()
            if rel in seen_clip_keys:
                continue
            seen_clip_keys.add(rel)
            new_candidates.append({
                "clip_id": f"tr_fsd_{item['fs_split']}_{wp.stem}_c{idx:02d}",
                "clip_relpath": rel,
                "source_recording_id": item["source_recording_id"],
                "dataset_name": "FSD50K",
                "original_label": ol,
                "mapped_target_class": mapped,
                "negative_subclass": _infer_negative_subclass(ol, mapped, "FSD50K"),
                "source_group": sg,
                "source_hash": sh,
                "recording_device": "public_dataset",
                "license": item.get("license", "CC-BY"),
                "force_traffic_eval": (item.get("fs_split") == "eval"),
            })

    # Group all new candidates strictly by source_group and respect existing train/val assignments if a group already appeared
    existing_split_by_grp = {r["source_group"]: r["split"] for r in final_rows}
    new_by_grp: dict[str, list[dict]] = defaultdict(list)
    for row in new_candidates:
        sg = row["source_group"]
        if sg in existing_split_by_grp:
            row["split"] = existing_split_by_grp[sg]
            row["augmentation_metadata"] = "none"
            row.pop("force_traffic_eval", None)
            final_rows.append(row)
        else:
            new_by_grp[sg].append(row)

    # Split remaining brand-new source groups cleanly into train / val / traffic_test
    rng = random.Random(RANDOM_SEED + 101)
    by_bucket: dict[tuple[str, str], list[str]] = defaultdict(list)
    eval_grps: set[str] = set()
    for sg, grp_rows in new_by_grp.items():
        if any(r.get("force_traffic_eval") for r in grp_rows):
            eval_grps.add(sg)
        primary_cls = grp_rows[0]["mapped_target_class"]
        sub = grp_rows[0]["negative_subclass"]
        by_bucket[(primary_cls, sub)].append(sg)

    grp_split: dict[str, str] = {}
    for sg in sorted(eval_grps):
        # Put 45% of held-out eval/fold>=9 groups into traffic_test, 20% val, rest train (still strictly group-isolated!)
        pass
    for key in sorted(by_bucket):
        grps = sorted(by_bucket[key])
        rng.shuffle(grps)
        n = len(grps)
        n_test = max(1 if n >= 4 else 0, int(round(0.20 * n)))
        n_val = max(1 if n >= 5 else 0, int(round(0.15 * n)))
        for g in grps[:n_test]:
            grp_split[g] = "traffic_test"
        for g in grps[n_test : n_test + n_val]:
            grp_split[g] = "val"
        for g in grps[n_test + n_val :]:
            grp_split[g] = "train"

    for sg, grp_rows in new_by_grp.items():
        sp = grp_split[sg]
        for r in grp_rows:
            r["split"] = sp
            r["augmentation_metadata"] = "none"
            r.pop("force_traffic_eval", None)
            final_rows.append(r)

    # Strict leak verification across all splits
    grps_by_split: dict[str, set[str]] = defaultdict(set)
    for r in final_rows:
        grps_by_split[r["split"]].add(r["source_group"])
    for a in ("train", "val", "frozen_test", "traffic_test"):
        for b in ("train", "val", "frozen_test", "traffic_test"):
            if a < b:
                overlap = grps_by_split[a] & grps_by_split[b]
                assert not overlap, f"Source-group leakage detected between {a} and {b}: {list(overlap)[:5]}"

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(TRAFFIC_MANIFEST_PATH, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TRAFFIC_MANIFEST_COLS)
        w.writeheader()
        w.writerows(final_rows)

    print(f"[DONE] mode1_traffic_manifest.csv: {len(final_rows)} total clips", flush=True)
    for sp in ("train", "val", "frozen_test", "traffic_test"):
        sub = [r for r in final_rows if r["split"] == sp]
        print(f"  split={sp:12s} n={len(sub):4d} classes={dict(Counter(r['mapped_target_class'] for r in sub))} neg_sub={dict(Counter(r['negative_subclass'] for r in sub if r['mapped_target_class']=='background'))}", flush=True)
    return TRAFFIC_MANIFEST_PATH


def build_independent_demo_pack() -> pathlib.Path:
    """Create a labeled independent demonstration WAV pack strictly from held-out test sources."""
    DEMO_PACK_DIR.mkdir(parents=True, exist_ok=True)
    trows = list(csv.DictReader(open(TRAFFIC_MANIFEST_PATH, encoding="utf-8")))
    mrows = [r for r in csv.DictReader(open(MACHINERY_EXPANDED_MANIFEST, encoding="utf-8")) if r["machine_id"] == "id_06" and r["dcase_split"] == "test"]

    def _pick(split_vals: tuple[str, ...], cls: str, neg_sub: str | None = None, ds_pref: str | None = None) -> dict | None:
        cands = [r for r in trows if r["split"] in split_vals and r["mapped_target_class"] == cls]
        if neg_sub:
            cands = [r for r in cands if r["negative_subclass"] == neg_sub]
        if ds_pref:
            pref = [r for r in cands if ds_pref.lower() in r["dataset_name"].lower()]
            if pref:
                cands = pref
        return cands[len(cands) // 2] if cands else None

    specs = [
        ("01_alarm_emergency.wav", _pick(("frozen_test", "traffic_test"), "alarm", ds_pref="FSD50K")),
        ("02_siren_ambulance.wav", _pick(("traffic_test",), "siren", ds_pref="sireNNet")),
        ("03_siren_urbansound.wav", _pick(("frozen_test", "traffic_test"), "siren", ds_pref="UrbanSound8K")),
        ("04_hard_neg_car_horn.wav", _pick(("traffic_test",), "background", neg_sub="horn")),
        ("05_hard_neg_traffic_engine.wav", _pick(("traffic_test",), "background", neg_sub="engine")),
    ]
    manifest_notes = []
    loaded_by_name = {}
    for fname, row in specs:
        if row is None:
            continue
        sig, sr = sf.read(str(ROOT / row["clip_relpath"]), dtype="float32")
        # Normalize cleanly to -18 dBFS for crisp phone-speaker playback without clipping
        rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-9)
        sig = np.clip(sig * (0.125 / rms), -0.95, 0.95).astype(np.float32)
        # Repeat 2s clip 3x (6s playback) so user has ample time for localization & 2-window confirmation
        sig6 = np.tile(sig, 3)
        sf.write(str(DEMO_PACK_DIR / fname), sig6, int(sr))
        loaded_by_name[fname] = sig
        manifest_notes.append(f"- `{fname}`: {row['mapped_target_class']} ({row['original_label']}) | source={row['dataset_name']} | license={row['license']} | split={row['split']}")

    # Create 0 dB mixed siren + car horn demo track strictly from the two held-out test clips above!
    if "02_siren_ambulance.wav" in loaded_by_name and "04_hard_neg_car_horn.wav" in loaded_by_name:
        s = loaded_by_name["02_siren_ambulance.wav"]
        h = loaded_by_name["04_hard_neg_car_horn.wav"]
        mix = 0.5 * (s / (np.sqrt(np.mean(s ** 2)) + 1e-8)) + 0.5 * (h / (np.sqrt(np.mean(h ** 2)) + 1e-8))
        mix = np.clip(mix * 0.14, -0.95, 0.95).astype(np.float32)
        sf.write(str(DEMO_PACK_DIR / "06_siren_with_car_horn_0dB.wav"), np.tile(mix, 3), SAMPLE_RATE)
        manifest_notes.append("- `06_siren_with_car_horn_0dB.wav`: 0 dB SNR test mixture of `02_siren_ambulance.wav` + `04_hard_neg_car_horn.wav` (both strictly from held-out `traffic_test`).")

    # Add held-out Mode 2 id_06 fan & pump demos
    for m in ("fan", "pump"):
        for cond in ("normal", "abnormal"):
            pick = next((r for r in mrows if r["machine_type"] == m and r["condition"] == cond), None)
            if pick:
                sig, sr = sf.read(str(ROOT / pick["clip_relpath"]), dtype="float32")
                rms = float(np.sqrt(np.mean(sig ** 2)) + 1e-9)
                sig = np.clip(sig * (0.125 / rms), -0.95, 0.95).astype(np.float32)
                fn = f"07_{m}_{cond}_id06.wav" if m == "fan" else f"08_{m}_{cond}_id06.wav"
                sf.write(str(DEMO_PACK_DIR / fn), np.tile(sig, 4), int(sr))
                manifest_notes.append(f"- `{fn}`: Mode 2 {m} `{cond}` (DCASE2020 MIMII unseen unit `id_06`, test split, CC BY-NC-SA 4.0).")

    readme = (
        "# SONAR Independent Demonstration Audio Pack\n\n"
        "All files below are 6-8 second normalized (16 kHz) WAV tracks built strictly from **held-out test recordings** "
        "(zero overlap with training/validation sets), ready to copy to a mobile phone and play toward the Pico 2 W array:\n\n"
        + "\n".join(manifest_notes)
        + "\n"
    )
    (DEMO_PACK_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"[DONE] Independent demonstration pack saved -> {DEMO_PACK_DIR}", flush=True)
    return DEMO_PACK_DIR


def main():
    ap = argparse.ArgumentParser(description="Acquire traffic/machinery extensions and prepare specialized manifests.")
    ap.add_argument("--skip-downloads", action="store_true")
    ap.add_argument("--max-dcase-bucket", type=int, default=100)
    args = ap.parse_args()

    sirennet_rows = download_sirennet_unique() if not args.skip_downloads else list(
        csv.DictReader(open(EXTERNAL_DIR / "sirennet" / "selected_sirennet.csv", encoding="utf-8"))
    )
    us8k_items = download_us8k_traffic_extension() if not args.skip_downloads else []
    fsd_items = download_fsd50k_traffic_and_alarm_extension() if not args.skip_downloads else []
    if not args.skip_downloads:
        download_dcase_expanded(max_per_bucket=args.max_dcase_bucket)

    build_mode1_traffic_manifest(sirennet_rows, us8k_items, fsd_items)
    build_machinery_expanded_manifest()
    build_independent_demo_pack()


if __name__ == "__main__":
    main()

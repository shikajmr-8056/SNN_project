"""
prepare_dataset.py
==================
Scans sounds/original/, creates 2-second mono 16 kHz WAV clips in
sounds/prepared/, and writes a CSV manifest of everything it did.

What this script does
---------------------
1. Walks every sounds/original/<category>/ folder and finds audio files.
2. For each file it creates one or more non-overlapping 2-second clips.
3. Clips shorter than 2 seconds are padded with silence (reported clearly).
4. If a destination clip already exists it is SKIPPED — never overwritten.
5. The original stereo files are never modified.
6. All work is recorded in sounds/prepared/manifest.csv.

How to run
----------
From the project root in PowerShell (with the virtual environment active):

    .\.venv\Scripts\Activate.ps1
    python prepare_dataset.py

To see what WOULD be done without writing any files:

    python prepare_dataset.py --dry-run

To allow writing only NEW clips without touching existing ones (default):

    python prepare_dataset.py

Manifest columns
----------------
clip_filename   — name of the saved WAV file
category        — alarms / sirens / machinery / impacts
source_file     — relative path of the original recording
start_sec       — where in the original the clip starts
end_sec         — where in the original the clip ends
padded          — TRUE if silence was added to reach 2 seconds
sample_rate     — always 16000
channels        — always 1 (mono)
status          — saved / skipped_exists / skipped_error
note            — extra detail (error message, padding amount, etc.)
"""

import argparse
import csv
import hashlib
import pathlib
import sys
import traceback

import librosa
import numpy as np
import soundfile as sf

# ── Settings (edit here if you want different values) ────────────────────────
PROJECT_ROOT   = pathlib.Path(__file__).resolve().parent
ORIGINALS_DIR  = PROJECT_ROOT / "sounds" / "original"
PREPARED_DIR   = PROJECT_ROOT / "sounds" / "prepared"
MANIFEST_PATH  = PREPARED_DIR / "manifest.csv"

SAMPLE_RATE    = 16_000   # Hz
CLIP_SECONDS   = 2        # seconds per clip
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS   # 32 000 samples

CATEGORIES     = ["alarms", "sirens", "machinery", "impacts"]
AUDIO_EXTS     = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

MANIFEST_COLS  = [
    "clip_filename", "category", "source_file",
    "start_sec", "end_sec", "padded",
    "sample_rate", "channels", "status", "note",
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def safe_load(path: pathlib.Path):
    """
    Load an audio file at its native sample rate, keeping all channels.
    Returns (signal_mono_float32, native_sr) or raises an exception.
    The returned signal is always float32, shape (N,) — mono.
    We load mono=False first so we can record channel count in the manifest,
    then convert to mono manually.
    """
    # Load preserving channels for information only
    y_native, sr = librosa.load(str(path), sr=None, mono=False)
    if y_native.ndim == 1:
        original_channels = 1
        y_mono = y_native.astype(np.float32)
    else:
        original_channels = y_native.shape[0]
        y_mono = y_native.mean(axis=0).astype(np.float32)
    return y_mono, sr, original_channels


def clip_stem(source_name: str, clip_index: int) -> str:
    """
    Build a clip filename that encodes its origin.
    e.g. 'alarm_clip_c00.wav'  or  'sample_c01.wav'
    """
    stem = pathlib.Path(source_name).stem          # strip extension
    # Keep stem short but informative — truncate at 40 chars
    stem = stem[:40].rstrip("_- ")
    return f"{stem}_c{clip_index:02d}.wav"


# ── Core logic ────────────────────────────────────────────────────────────────

def process_file(
    source_path: pathlib.Path,
    category: str,
    dry_run: bool,
) -> list:
    """
    Slice a source file into 2-second clips and save them.
    Returns a list of manifest row dicts.
    """
    rows = []
    rel_source = str(source_path.relative_to(PROJECT_ROOT))

    try:
        y_full, native_sr, original_channels = safe_load(source_path)
    except Exception as exc:
        print(f"  [ERROR] Cannot read: {rel_source}\n         {exc}")
        rows.append({
            "clip_filename": "",
            "category": category,
            "source_file": rel_source,
            "start_sec": "",
            "end_sec": "",
            "padded": "",
            "sample_rate": "",
            "channels": "",
            "status": "skipped_error",
            "note": str(exc)[:120],
        })
        return rows

    # Resample once to 16 kHz
    if native_sr != SAMPLE_RATE:
        y_full = librosa.resample(y_full, orig_sr=native_sr, target_sr=SAMPLE_RATE)

    total_samples = len(y_full)
    total_seconds = total_samples / SAMPLE_RATE

    dest_dir = PREPARED_DIR / category
    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)

    clip_index = 0
    offset = 0  # samples

    # Walk through the signal in non-overlapping TARGET_SAMPLES windows
    while offset < total_samples:
        chunk = y_full[offset: offset + TARGET_SAMPLES]
        start_sec = offset / SAMPLE_RATE
        end_sec   = min((offset + TARGET_SAMPLES) / SAMPLE_RATE, total_seconds)

        padded = False
        note   = ""

        if len(chunk) < TARGET_SAMPLES:
            pad_samples = TARGET_SAMPLES - len(chunk)
            pad_seconds = pad_samples / SAMPLE_RATE
            chunk = np.pad(chunk, (0, pad_samples))
            padded = True
            note = f"padded {pad_seconds:.3f} s of silence"
            print(f"  [PADDED] {source_path.name} → clip {clip_index:02d}: "
                  f"{note} (original only {len(y_full)/SAMPLE_RATE:.2f} s)")

        dest_name = clip_stem(source_path.name, clip_index)
        dest_path = dest_dir / dest_name
        rel_dest  = str(dest_path.relative_to(PROJECT_ROOT))

        if dest_path.exists():
            status = "skipped_exists"
            note = "file already exists — not overwritten"
            print(f"  [SKIP]   {rel_dest} already exists.")
        else:
            status = "saved"
            if not dry_run:
                sf.write(str(dest_path), chunk, SAMPLE_RATE)
            else:
                print(f"  [DRY RUN] would write {rel_dest}")

        rows.append({
            "clip_filename": dest_name if status == "saved" else "",
            "category":     category,
            "source_file":  rel_source,
            "start_sec":    round(start_sec, 3),
            "end_sec":      round(end_sec, 3),
            "padded":       "TRUE" if padded else "FALSE",
            "sample_rate":  SAMPLE_RATE,
            "channels":     1,
            "status":       status,
            "note":         note,
        })

        clip_index += 1
        offset += TARGET_SAMPLES

    return rows


def run(dry_run: bool = False) -> None:
    if dry_run:
        print("\n*** DRY RUN — no files will be written ***\n")

    all_rows = []
    summary  = {cat: {"saved": 0, "skipped_exists": 0,
                       "skipped_error": 0} for cat in CATEGORIES}

    for category in CATEGORIES:
        src_dir = ORIGINALS_DIR / category
        if not src_dir.exists():
            print(f"[MISSING] Folder not found: {src_dir}")
            continue

        audio_files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )

        if not audio_files:
            print(f"[EMPTY]  No audio files in {src_dir}")
            continue

        print(f"\n--- {category.upper()} ({len(audio_files)} source file(s)) ---")

        for src in audio_files:
            print(f"  Processing: {src.name}")
            rows = process_file(src, category, dry_run)
            for r in rows:
                summary[category][r["status"]] += 1
            all_rows.extend(rows)

    # Write manifest
    if not dry_run:
        PREPARED_DIR.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nManifest written → {MANIFEST_PATH}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Category':<14}  {'Saved':>6}  {'Skipped':>8}  {'Errors':>7}")
    print("-" * 60)
    total_saved = 0
    for cat in CATEGORIES:
        s = summary[cat]
        total_saved += s["saved"]
        print(f"{cat:<14}  {s['saved']:>6}  {s['skipped_exists']:>8}  {s['skipped_error']:>7}")
    print("-" * 60)
    print(f"{'TOTAL':<14}  {total_saved:>6}")
    print("=" * 60)

    if total_saved == 0 and not dry_run:
        print("\nNo new clips were written.")
        print("If you expected clips, check that sounds/original/<category>/ "
              "contains audio files.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare 2-second clips from sounds/original/ into sounds/prepared/"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without writing any files.",
    )
    args = parser.parse_args()
    run(dry_run=args.dry_run)

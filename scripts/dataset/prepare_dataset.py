"""
prepare_dataset.py
==================
Safely prepares 2-second mono 16 kHz WAV clips from dataset/raw/
and maintains an append-only manifest at dataset/manifests/manifest.csv.

KEY SAFETY RULES
----------------
* Never overwrites an existing clip.
* Never overwrites the existing manifest.  New rows are appended.
* Backs up the manifest before every update.
* Writes the manifest to a temporary file first, then renames it
  atomically, so a crash cannot corrupt the previous version.
* Reports clips on disk that are not in the manifest (needs review).
* Reports exact-duplicate source files by SHA-256 hash.

HOW TO RUN (from the project root in PowerShell)
-------------------------------------------------
Activate the virtual environment once per session:
    .\.venv\Scripts\Activate.ps1

Preview what would happen without writing anything:
    python scripts/dataset/prepare_dataset.py --dry-run

Prepare clips from any new source files (skips existing clips):
    python scripts/dataset/prepare_dataset.py

Scan and report only — no clips written, manifest not changed:
    python scripts/dataset/prepare_dataset.py --report-only

MANIFEST COLUMNS
----------------
clip_id        Unique identifier: source_id + category + zero-padded index
clip_filename  Name of the saved WAV file (empty if not saved)
category       alarms / sirens / machinery / impacts
source_id      First 8 hex characters of the source file SHA-256
source_hash    Full SHA-256 of the source file at preparation time
source_file    Relative path of the original recording
source_group   Name of the source group (all clips from related recordings
               share the same value).  "unknown" means not yet confirmed.
start_sec      Where in the original the clip starts
end_sec        Where in the original the clip ends
padded         TRUE if silence was added to reach 2 seconds
pad_sec        How many seconds of silence were added (0.0 if not padded)
sample_rate    Always 16000
channels       Always 1 (mono)
clip_hash      SHA-256 of the saved clip file (empty if not saved)
status         saved / skipped_exists / skipped_error / dry_run
note           Human-readable detail
"""

import argparse
import csv
import hashlib
import os
import pathlib
import shutil
import sys
import tempfile
import time

import librosa
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PROJECT_ROOT  = pathlib.Path(__file__).resolve().parents[2]
ORIGINALS_DIR = PROJECT_ROOT / "dataset" / "raw"
PREPARED_DIR  = PROJECT_ROOT / "dataset" / "processed"
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "manifests" / "manifest.csv"

SAMPLE_RATE    = 16_000
CLIP_SECONDS   = 2
TARGET_SAMPLES = SAMPLE_RATE * CLIP_SECONDS   # 32 000

CATEGORIES  = ["alarms", "sirens", "machinery", "impacts"]
AUDIO_EXTS  = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

# Source groups known to contain related recordings.
# Key  = canonical group name.
# Value = set of SHA-256 hashes of files that belong to this group.
# alarm_clip.wav (fb6b1fff…) is an excerpt of sample.mp3 (419f4dbf…).
KNOWN_SOURCE_GROUPS = {
    "alarm_sample_group": {
        "fb6b1fff76dd873bc57b39df6e07c7a74f351438cbce1be43b069a6ebd80aff0",
        "419f4dbfce40bb6d679458c256f7634b5ed308e64f2686221a68628a1b861589",
    },
}

MANIFEST_COLS = [
    "clip_id", "clip_filename", "category",
    "source_id", "source_hash", "source_file", "source_group",
    "start_sec", "end_sec",
    "padded", "pad_sec",
    "sample_rate", "channels",
    "clip_hash", "status", "note",
]


# ---------------------------------------------------------------------------
# Hash helpers
# ---------------------------------------------------------------------------

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Source group lookup
# ---------------------------------------------------------------------------

def source_group_for(full_hash: str) -> str:
    """
    Return the group name if the hash belongs to a known source group,
    otherwise return 'unknown'.
    """
    for name, hashes in KNOWN_SOURCE_GROUPS.items():
        if full_hash in hashes:
            return name
    return "unknown"


# ---------------------------------------------------------------------------
# Clip filename builder  (collision-safe)
# ---------------------------------------------------------------------------

def clip_filename(source_id: str, category: str, index: int) -> str:
    """
    Build a clip filename that is unique even when two source files share
    a stem or have similar long names.

    Format:  <source_id>_<category>_c<NNN>.wav
    Example: fb6b1fff_alarms_c000.wav
    """
    return f"{source_id}_{category}_c{index:03d}.wav"


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------

def load_manifest() -> list:
    """Return existing manifest rows, or an empty list if none exists."""
    if not MANIFEST_PATH.exists():
        return []
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def backup_manifest() -> pathlib.Path | None:
    """Copy the manifest to a timestamped backup file and return the path."""
    if not MANIFEST_PATH.exists():
        return None
    ts   = time.strftime("%Y%m%d_%H%M%S")
    backups_dir = MANIFEST_PATH.parent / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    dest = backups_dir / f"manifest_backup_{ts}.csv"
    shutil.copy2(MANIFEST_PATH, dest)
    return dest


def save_manifest(rows: list) -> None:
    """
    Write rows to manifest.csv atomically via a temporary file.
    If the write fails partway through, the original manifest is untouched.
    """
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=MANIFEST_PATH.parent, prefix="manifest_tmp_", suffix=".csv"
    )
    try:
        with os.fdopen(tmp_fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
            writer.writeheader()
            writer.writerows(rows)
        # Atomic rename — replaces manifest.csv only after the full write succeeds
        shutil.move(tmp_path, MANIFEST_PATH)
    except Exception:
        # Clean up the temp file if anything went wrong
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def safe_load_mono(path: pathlib.Path):
    """
    Load audio at its native sample rate, return mono float32 signal.
    Raises an exception if the file cannot be read.
    """
    y, sr = librosa.load(str(path), sr=None, mono=False)
    if y.ndim > 1:
        y = y.mean(axis=0)
    return y.astype(np.float32), int(sr)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_source(
    source_path: pathlib.Path,
    category: str,
    source_hash: str,
    source_id: str,
    source_group: str,
    existing_clip_ids: set,
    dry_run: bool,
) -> list:
    """
    Slice one source file into clips.  Returns new manifest rows only
    (rows for clips that already exist in the manifest are not returned).
    """
    new_rows = []
    rel_source = str(source_path.relative_to(PROJECT_ROOT))
    dest_dir   = PREPARED_DIR / category

    # --- load audio --------------------------------------------------------
    try:
        y_full, native_sr = safe_load_mono(source_path)
    except Exception as exc:
        print(f"  [ERROR] Cannot read {source_path.name}: {exc}")
        new_rows.append(_error_row(
            category, source_id, source_hash, rel_source, source_group, str(exc)
        ))
        return new_rows

    if native_sr != SAMPLE_RATE:
        y_full = librosa.resample(y_full, orig_sr=native_sr, target_sr=SAMPLE_RATE)

    total_samples = len(y_full)
    total_seconds = total_samples / SAMPLE_RATE

    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)

    # --- slice into clips --------------------------------------------------
    index  = 0
    offset = 0

    while offset < total_samples:
        chunk     = y_full[offset: offset + TARGET_SAMPLES]
        start_sec = round(offset / SAMPLE_RATE, 3)
        end_sec   = round(min((offset + TARGET_SAMPLES) / SAMPLE_RATE,
                              total_seconds), 3)
        padded    = len(chunk) < TARGET_SAMPLES
        pad_sec   = 0.0

        if padded:
            pad_sec = round((TARGET_SAMPLES - len(chunk)) / SAMPLE_RATE, 3)
            chunk   = np.pad(chunk, (0, TARGET_SAMPLES - len(chunk)))
            print(f"  [PADDED] {source_path.name} clip {index:03d}: "
                  f"added {pad_sec:.3f} s silence")

        fname  = clip_filename(source_id, category, index)
        c_id   = f"{source_id}_{category}_{index:03d}"
        dest   = dest_dir / fname

        # Skip if this clip_id is already in the manifest
        if c_id in existing_clip_ids:
            index  += 1
            offset += TARGET_SAMPLES
            continue

        # Skip if the file exists on disk but is NOT in the manifest
        if dest.exists():
            print(f"  [REVIEW] {fname} exists on disk but is not in the manifest. "
                  f"Skipping — add it manually if needed.")
            new_rows.append({
                "clip_id":       c_id,
                "clip_filename": fname,
                "category":      category,
                "source_id":     source_id,
                "source_hash":   source_hash,
                "source_file":   rel_source,
                "source_group":  source_group,
                "start_sec":     start_sec,
                "end_sec":       end_sec,
                "padded":        "TRUE" if padded else "FALSE",
                "pad_sec":       pad_sec,
                "sample_rate":   SAMPLE_RATE,
                "channels":      1,
                "clip_hash":     "",
                "status":        "skipped_exists",
                "note":          "file on disk but not in manifest — needs manual review",
            })
            index  += 1
            offset += TARGET_SAMPLES
            continue

        # --- write clip ----------------------------------------------------
        if dry_run:
            clip_hash = ""
            status    = "dry_run"
            note      = ""
            print(f"  [DRY RUN] would write {fname}")
        else:
            audio_bytes = (chunk * 32768).astype(np.int16).tobytes()
            clip_hash   = sha256_bytes(audio_bytes)
            sf.write(str(dest), chunk, SAMPLE_RATE)
            status = "saved"
            note   = f"padded {pad_sec:.3f} s" if padded else ""
            print(f"  [SAVED]  {fname}")

        new_rows.append({
            "clip_id":       c_id,
            "clip_filename": fname,
            "category":      category,
            "source_id":     source_id,
            "source_hash":   source_hash,
            "source_file":   rel_source,
            "source_group":  source_group,
            "start_sec":     start_sec,
            "end_sec":       end_sec,
            "padded":        "TRUE" if padded else "FALSE",
            "pad_sec":       pad_sec,
            "sample_rate":   SAMPLE_RATE,
            "channels":      1,
            "clip_hash":     clip_hash,
            "status":        status,
            "note":          note,
        })

        index  += 1
        offset += TARGET_SAMPLES

    return new_rows


def _error_row(category, source_id, source_hash, rel_source,
               source_group, error_msg) -> dict:
    return {
        "clip_id":       "",
        "clip_filename": "",
        "category":      category,
        "source_id":     source_id,
        "source_hash":   source_hash,
        "source_file":   rel_source,
        "source_group":  source_group,
        "start_sec":     "",   "end_sec":    "",
        "padded":        "",   "pad_sec":    "",
        "sample_rate":   "",   "channels":   "",
        "clip_hash":     "",
        "status":        "skipped_error",
        "note":          error_msg[:200],
    }


# ---------------------------------------------------------------------------
# Duplicate source detection
# ---------------------------------------------------------------------------

def find_duplicate_sources(audio_files: list) -> dict:
    """
    Hash every source file and return a dict mapping SHA-256 → [paths]
    for any hash that appears more than once.
    """
    from collections import defaultdict
    hmap = defaultdict(list)
    for path, h in audio_files:
        hmap[h].append(path)
    return {h: paths for h, paths in hmap.items() if len(paths) > 1}


# ---------------------------------------------------------------------------
# Untracked clips report
# ---------------------------------------------------------------------------

def report_untracked(existing_rows: list) -> None:
    """Print clips on disk that are not in the manifest."""
    tracked = set(r["clip_filename"] for r in existing_rows if r.get("clip_filename"))
    untracked = []
    for cat in CATEGORIES:
        d = PREPARED_DIR / cat
        if not d.exists():
            continue
        for p in sorted(d.glob("*.wav")):
            if p.name not in tracked:
                untracked.append(f"  {cat}/{p.name}")

    if untracked:
        print("\n[UNTRACKED CLIPS] The following WAV files are in dataset/processed/")
        print("but have no entry in the manifest.  They were probably created by")
        print("an earlier script and are safe, but are not yet properly tracked:")
        for u in untracked:
            print(u)
    else:
        print("\n[OK] All clips on disk are present in the manifest.")


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------

def run(dry_run: bool = False, report_only: bool = False) -> None:
    if dry_run:
        print("\n*** DRY RUN — no files or manifest will be written ***\n")
    if report_only:
        print("\n*** REPORT ONLY — no files or manifest will be written ***\n")

    # 1. Load the existing manifest
    existing_rows = load_manifest()
    existing_clip_ids = set(
        r["clip_id"] for r in existing_rows if r.get("clip_id")
    )
    print(f"Existing manifest: {len(existing_rows)} rows, "
          f"{len(existing_clip_ids)} unique clip IDs.")

    # 2. Report untracked clips
    report_untracked(existing_rows)

    if report_only:
        _print_summary_from_rows(existing_rows)
        return

    # 3. Collect source files and their hashes
    print("\nScanning source files...")
    all_sources = []   # (path, category, hash)
    for cat in CATEGORIES:
        src_dir = ORIGINALS_DIR / cat
        if not src_dir.exists():
            print(f"  [MISSING] No folder: {src_dir}")
            continue
        files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        for p in files:
            h = sha256_file(p)
            all_sources.append((p, cat, h))
            print(f"  {cat}/{p.name}  [{h[:8]}]")

    # 4. Report exact-duplicate source files
    from collections import defaultdict
    hash_to_sources = defaultdict(list)
    for path, cat, h in all_sources:
        hash_to_sources[h].append((cat, path))
    dupes = {h: v for h, v in hash_to_sources.items() if len(v) > 1}
    if dupes:
        print("\n[DUPLICATE SOURCES] These source files are byte-for-byte identical:")
        for h, entries in dupes.items():
            print(f"  hash {h[:16]}...")
            for cat, p in entries:
                print(f"    {cat}/{p.name}")
        print("  Keeping all copies. Clips will only be generated from the first"
              " occurrence in each category to avoid exact-duplicate clips.")

    # 5. Track which (hash, category) pairs we have already processed
    processed = set(
        (r["source_hash"], r["category"])
        for r in existing_rows
        if r.get("source_hash") and r.get("category")
    )

    # 6. Back up manifest before any changes
    if not dry_run and not report_only:
        backup = backup_manifest()
        if backup:
            print(f"\nManifest backed up → {backup.name}")

    # 7. Process each source file
    new_rows = []
    summary  = {cat: {"saved": 0, "skipped_exists": 0, "skipped_error": 0,
                       "dry_run": 0} for cat in CATEGORIES}

    seen_hashes_per_cat = defaultdict(set)

    for source_path, category, source_hash in all_sources:
        source_id    = source_hash[:8]
        source_group = source_group_for(source_hash)

        # Skip duplicates within the same category (keep first occurrence only)
        if source_hash in seen_hashes_per_cat[category]:
            print(f"\n  [SKIP DUPLICATE] {category}/{source_path.name} "
                  f"is byte-identical to an already-processed file in {category}.")
            continue
        seen_hashes_per_cat[category].add(source_hash)

        # Check if this source was already fully processed
        already_done = (source_hash, category) in processed
        if already_done:
            print(f"\n  [ALREADY PROCESSED] {category}/{source_path.name} "
                  f"— all clips already in manifest.")
            continue

        print(f"\n--- {category.upper()}: {source_path.name} [{source_id}] ---")
        rows = process_source(
            source_path, category, source_hash, source_id, source_group,
            existing_clip_ids, dry_run,
        )

        for r in rows:
            st = r.get("status", "")
            if st in summary[category]:
                summary[category][st] += 1

        new_rows.extend(rows)

    # 8. Write updated manifest (append new rows to existing ones)
    if not dry_run and new_rows:
        all_rows = existing_rows + new_rows
        save_manifest(all_rows)
        print(f"\nManifest updated: {len(existing_rows)} existing + "
              f"{len(new_rows)} new = {len(all_rows)} total rows.")
        print(f"Manifest location: {MANIFEST_PATH}")
    elif not dry_run:
        print("\nNo new rows to add to the manifest.")

    # 9. Summary table
    print("\n" + "=" * 62)
    print("SUMMARY OF THIS RUN")
    print("=" * 62)
    print(f"{'Category':<14}  {'Saved':>6}  {'DryRun':>7}  {'Skipped':>8}  {'Errors':>7}")
    print("-" * 62)
    total_saved = 0
    for cat in CATEGORIES:
        s = summary[cat]
        total_saved += s["saved"]
        print(f"{cat:<14}  {s['saved']:>6}  {s['dry_run']:>7}  "
              f"{s['skipped_exists']:>8}  {s['skipped_error']:>7}")
    print("-" * 62)
    print(f"{'TOTAL':<14}  {total_saved:>6}")
    print("=" * 62)

    _print_summary_from_rows(existing_rows + ([] if dry_run else new_rows))


def _print_summary_from_rows(rows: list) -> None:
    """Print per-category clip and source counts from a list of manifest rows."""
    from collections import defaultdict, Counter
    cat_clips   = Counter(r["category"] for r in rows if r.get("status") in
                          ("saved", "skipped_exists"))
    cat_sources = defaultdict(set)
    cat_groups  = defaultdict(set)
    for r in rows:
        if r.get("source_hash"):
            cat_sources[r["category"]].add(r["source_hash"])
        if r.get("source_group") and r["source_group"] != "unknown":
            cat_groups[r["category"]].add(r["source_group"])

    print("\n" + "=" * 62)
    print("DATASET OVERVIEW (from manifest)")
    print("=" * 62)
    print(f"{'Category':<14}  {'Clips':>6}  {'Sources':>8}  {'Groups':>7}  {'IndepSrc':>9}")
    print("-" * 62)
    for cat in CATEGORIES:
        clips   = cat_clips[cat]
        sources = len(cat_sources[cat])
        groups  = len(cat_groups[cat]) if cat_groups[cat] else "unknown"
        # Independent sources = sources not in a known multi-file group
        # Each group counts as 1; lone sources each count as 1
        indep = _count_independent(cat_sources[cat])
        print(f"{cat:<14}  {clips:>6}  {sources:>8}  {str(groups):>7}  {str(indep):>9}")
    print("=" * 62)
    print("  Sources  = distinct SHA-256 hashes (files)")
    print("  Groups   = named source groups (related files combined)")
    print("  IndepSrc = confirmed independent recordings")
    print("             'unknown' = not yet verified")


def _count_independent(source_hashes: set) -> str:
    """
    Count how many independent recordings are represented by a set of hashes.
    Hashes that belong to the same KNOWN_SOURCE_GROUPS entry count as 1.
    Hashes not in any known group: each counts as 1 but is marked unknown.
    """
    if not source_hashes:
        return "0"

    counted_groups = set()
    independent    = 0
    has_unknown    = False

    for h in source_hashes:
        group = source_group_for(h)
        if group == "unknown":
            has_unknown = True
            independent += 1
        elif group not in counted_groups:
            counted_groups.add(group)
            independent += 1

    if has_unknown:
        return f"{independent}*"   # * means some are unconfirmed
    return str(independent)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Safely prepare 2-second clips from dataset/raw/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/dataset/prepare_dataset.py --dry-run      Preview without writing anything
  python scripts/dataset/prepare_dataset.py                Prepare new clips, keep existing ones
  python scripts/dataset/prepare_dataset.py --report-only  Show manifest summary, no changes
""",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would happen without writing any files.",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Print a summary of the current manifest without making changes.",
    )
    args = parser.parse_args()

    if args.dry_run and args.report_only:
        print("Error: --dry-run and --report-only cannot be used together.")
        sys.exit(1)

    run(dry_run=args.dry_run, report_only=args.report_only)

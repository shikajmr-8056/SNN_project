"""
migrate_manifest.py
-------------------
One-time script: upgrades the existing manifest.csv (old 10-column format)
to the new 16-column format used by the improved prepare_dataset.py.

Adds: clip_id, source_id, source_hash, source_group, pad_sec, clip_hash
Makes a timestamped backup before writing anything.
Uses an atomic write (temp file + rename) so a crash cannot corrupt the manifest.

Run once from the project root:
    python scripts/dataset/migrate_manifest.py
"""

import csv
import hashlib
import os
import pathlib
import re
import shutil
import tempfile
import time

PROJECT   = pathlib.Path(__file__).resolve().parents[2]
PREPARED  = PROJECT / "dataset" / "processed"
MANIFEST  = PROJECT / "dataset" / "manifests" / "manifest.csv"

KNOWN_GROUPS = {
    "fb6b1fff76dd873bc57b39df6e07c7a74f351438cbce1be43b069a6ebd80aff0": "alarm_sample_group",
    "419f4dbfce40bb6d679458c256f7634b5ed308e64f2686221a68628a1b861589": "alarm_sample_group",
}

NEW_COLS = [
    "clip_id", "clip_filename", "category",
    "source_id", "source_hash", "source_file", "source_group",
    "start_sec", "end_sec",
    "padded", "pad_sec",
    "sample_rate", "channels",
    "clip_hash", "status", "note",
]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not MANIFEST.exists():
        print("No manifest found at", MANIFEST)
        return

    rows_old = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    print("Old rows:", len(rows_old))

    # Check whether migration has already been done
    if rows_old and "source_hash" in rows_old[0]:
        print("Manifest already has 'source_hash' column — already migrated.")
        return

    # Cache source hashes (hash each file only once)
    src_cache = {}

    rows_new = []
    problems = []

    for i, r in enumerate(rows_old):
        src_rel  = r.get("source_file", "")
        src_path = PROJECT / src_rel if src_rel else None

        if src_path is not None and src_path not in src_cache:
            if src_path.exists():
                src_cache[src_path] = sha256_file(src_path)
            else:
                src_cache[src_path] = ""

        src_hash = src_cache.get(src_path, "") if src_path else ""
        src_id   = src_hash[:8] if src_hash else "unknown"
        src_grp  = KNOWN_GROUPS.get(src_hash, "unknown")

        cat   = r.get("category", "")
        fname = r.get("clip_filename", "")

        clip_id = f"{src_id}_{cat}_{i:04d}" if src_id != "unknown" else f"unk_{cat}_{i:04d}"

        clip_path = PREPARED / cat / fname if fname else None
        if clip_path and clip_path.exists():
            clip_hash = sha256_file(clip_path)
        else:
            clip_hash = ""
            if fname:
                problems.append(f"Clip missing on disk: {cat}/{fname}")

        pad_sec = "0.0"
        note = r.get("note", "")
        m = re.search(r"padded ([0-9.]+) s", note)
        if m:
            pad_sec = m.group(1)

        rows_new.append({
            "clip_id":       clip_id,
            "clip_filename": fname,
            "category":      cat,
            "source_id":     src_id,
            "source_hash":   src_hash,
            "source_file":   src_rel,
            "source_group":  src_grp,
            "start_sec":     r.get("start_sec", ""),
            "end_sec":       r.get("end_sec", ""),
            "padded":        r.get("padded", ""),
            "pad_sec":       pad_sec,
            "sample_rate":   r.get("sample_rate", ""),
            "channels":      r.get("channels", ""),
            "clip_hash":     clip_hash,
            "status":        r.get("status", ""),
            "note":          note,
        })

    # Backup before writing
    ts  = time.strftime("%Y%m%d_%H%M%S")
    bak_dir = MANIFEST.parent / "backups"
    bak_dir.mkdir(parents=True, exist_ok=True)
    bak = bak_dir / f"manifest_backup_{ts}.csv"
    shutil.copy2(MANIFEST, bak)
    print("Backed up to:", bak.name)

    # Atomic write
    fd, tmp_path = tempfile.mkstemp(dir=MANIFEST.parent, prefix="manifest_tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=NEW_COLS)
            writer.writeheader()
            writer.writerows(rows_new)
        shutil.move(tmp_path, MANIFEST)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    print(f"Migration complete: {len(rows_new)} rows written.")

    if problems:
        print("\nProblems detected:")
        for p in problems:
            print(" ", p)
    else:
        print("No missing clips detected.")


if __name__ == "__main__":
    main()

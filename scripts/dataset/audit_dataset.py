# audit_dataset.py
# Scan dataset/raw/ and report every audio file's metadata.
# Detects exact duplicate files using SHA256 hashes.
#
# Run from the project root:
#   python scripts/dataset/audit_dataset.py

import os
import hashlib
from pathlib import Path
from collections import defaultdict

import librosa
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIR     = PROJECT_ROOT / "dataset" / "raw"

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            h.update(block)
    return h.hexdigest()


def audio_info(path: Path) -> dict:
    info = dict(path=path, filename=path.name, category=path.parent.name,
                duration=None, sample_rate=None, channels=None, error=None, hash=None)
    try:
        fi = sf.info(path)
        info.update(duration=round(fi.duration, 2),
                    sample_rate=fi.samplerate, channels=fi.channels)
    except Exception as e1:
        try:
            y, sr = librosa.load(path, sr=None, mono=False)
            info.update(sample_rate=sr,
                        channels=1 if y.ndim == 1 else y.shape[0],
                        duration=round((y.shape[-1] if y.ndim > 1 else len(y)) / sr, 2))
        except Exception as e2:
            info["error"] = f"{e1}; {e2}"
    try:
        info["hash"] = file_hash(path)
    except Exception as e:
        info["hash"] = f"ERROR: {e}"
    return info


def main():
    if not SCAN_DIR.exists():
        print(f"Directory not found: {SCAN_DIR}")
        return

    files = [p for p in SCAN_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS]
    if not files:
        print("No audio files found.")
        return

    records = [audio_info(p) for p in sorted(files)]

    # ── Per-category table ────────────────────────────────────────────────────
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    total_dur = 0.0
    print("\n" + "=" * 95)
    print("AUDIO DATASET AUDIT")
    print("=" * 95)

    for cat in sorted(by_cat):
        print(f"\n📁 {cat.upper()}")
        print(f"  {'Filename':<50} {'Duration':>10}  {'Rate':>8}  {'Ch':>3}  Status")
        print("  " + "-" * 80)
        for r in by_cat[cat]:
            dur = f"{r['duration']:.2f} s" if r['duration'] else "N/A"
            sr  = f"{r['sample_rate']} Hz" if r['sample_rate'] else "N/A"
            ch  = str(r['channels']) if r['channels'] else "N/A"
            st  = "✅ OK" if not r['error'] else "❌ ERROR"
            fn  = r['filename'][:48] + ".." if len(r['filename']) > 50 else r['filename']
            print(f"  {fn:<50} {dur:>10}  {sr:>8}  {ch:>3}  {st}")
            if r['error']:
                print(f"    └─ {r['error']}")
            if r['duration']:
                total_dur += r['duration']

    # ── Summary ───────────────────────────────────────────────────────────────
    errors = sum(1 for r in records if r["error"])
    print(f"\n{'='*95}")
    print("SUMMARY")
    print(f"{'='*95}")
    print(f"  Total files   : {len(records)}")
    print(f"  Errors        : {errors}")
    print(f"  Total duration: {total_dur:.1f} s ({total_dur/60:.1f} min)")

    # ── Duplicate detection ───────────────────────────────────────────────────
    hash_map = defaultdict(list)
    for r in records:
        if r["hash"] and not r["hash"].startswith("ERROR"):
            hash_map[r["hash"]].append(r["filename"])
    dupes = {h: v for h, v in hash_map.items() if len(v) > 1}

    print(f"\n{'='*95}")
    print("DUPLICATE DETECTION")
    print(f"{'='*95}")
    if dupes:
        for h, names in dupes.items():
            print(f"  Hash {h[:16]}…  →  {', '.join(names)}")
    else:
        print("  ✅ No exact duplicates found.")

    # ── Known source groups ───────────────────────────────────────────────────
    print(f"\n{'='*95}")
    print("KNOWN RELATED FILES  (excerpts from the same source count as ONE recording)")
    print(f"{'='*95}")
    print("  alarms/sample.mp3  and  alarms/alarm_clip.wav")
    print("    └─ alarm_clip.wav was cut from sample.mp3  →  counts as 1 independent source")
    print("\n  Add more groups here as you identify them.")

    print(f"\n{'='*95}\n")


if __name__ == "__main__":
    main()

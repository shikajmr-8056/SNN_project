"""
audit_dataset.py
Purpose: Scan and audit all audio files in the raw dataset folders.

This script:
1. Lists all audio files in dataset/raw/ subfolders
2. Reports: filename, category, duration, sample rate, channels, any errors
3. Detects exact duplicate files using SHA256 hash
4. Tracks which files came from the same original source (manual input)
5. Counts independent recordings vs derived excerpts

Usage:
    python audit_dataset.py
"""

import os
import hashlib
from pathlib import Path
import librosa
import soundfile as sf
from collections import defaultdict


def compute_file_hash(filepath):
    """Compute SHA256 hash of a file to detect exact duplicates."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        # Read file in chunks to handle large files
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def get_audio_info(filepath):
    """
    Extract audio metadata: duration, sample rate, channels.
    Returns dict with info or error message.
    """
    info = {
        'filepath': filepath,
        'filename': os.path.basename(filepath),
        'category': os.path.basename(os.path.dirname(filepath)),
        'duration_sec': None,
        'sample_rate': None,
        'channels': None,
        'error': None,
        'file_hash': None
    }
    
    try:
        # Try using soundfile first (faster, more reliable)
        file_info = sf.info(filepath)
        info['duration_sec'] = round(file_info.duration, 2)
        info['sample_rate'] = file_info.samplerate
        info['channels'] = file_info.channels
        
    except Exception as e_sf:
        # Fallback to librosa if soundfile fails
        try:
            y, sr = librosa.load(filepath, sr=None, mono=False)
            info['sample_rate'] = sr
            if y.ndim == 1:
                info['channels'] = 1
                info['duration_sec'] = round(len(y) / sr, 2)
            else:
                info['channels'] = y.shape[0]
                info['duration_sec'] = round(y.shape[1] / sr, 2)
                
        except Exception as e_librosa:
            info['error'] = f"soundfile: {str(e_sf)[:40]}; librosa: {str(e_librosa)[:40]}"
    
    # Compute file hash
    try:
        info['file_hash'] = compute_file_hash(filepath)
    except Exception as e:
        info['file_hash'] = f"ERROR: {str(e)[:30]}"
    
    return info


def scan_dataset(dataset_root):
    """
    Scan all subdirectories in dataset/raw/ and collect audio file info.
    
    Returns:
        list of dict: Audio file information
    """
    raw_dir = os.path.join(dataset_root, "raw")
    
    if not os.path.exists(raw_dir):
        print(f"❌ Error: {raw_dir} does not exist!")
        return []
    
    # Supported audio extensions
    audio_extensions = ('.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac')
    
    audio_files = []
    
    # Scan all subdirectories
    for root, dirs, files in os.walk(raw_dir):
        for filename in files:
            if filename.lower().endswith(audio_extensions):
                filepath = os.path.join(root, filename)
                audio_files.append(filepath)
    
    # Get info for each file
    file_info_list = []
    for filepath in sorted(audio_files):
        info = get_audio_info(filepath)
        file_info_list.append(info)
    
    return file_info_list


def find_duplicates(file_info_list):
    """
    Find exact duplicate files based on SHA256 hash.
    
    Returns:
        dict: hash -> list of filenames with that hash
    """
    hash_to_files = defaultdict(list)
    
    for info in file_info_list:
        if info['file_hash'] and not info['file_hash'].startswith("ERROR"):
            hash_to_files[info['file_hash']].append(info['filename'])
    
    # Keep only hashes that appear more than once
    duplicates = {h: files for h, files in hash_to_files.items() if len(files) > 1}
    
    return duplicates


def print_summary(file_info_list):
    """Print a formatted summary of all audio files."""
    
    print("\n" + "=" * 100)
    print("📂 AUDIO DATASET AUDIT REPORT")
    print("=" * 100)
    
    if not file_info_list:
        print("\n❌ No audio files found in dataset/raw/")
        return
    
    # Group by category
    by_category = defaultdict(list)
    for info in file_info_list:
        by_category[info['category']].append(info)
    
    total_duration = 0
    total_files = 0
    error_count = 0
    
    # Print each category
    for category in sorted(by_category.keys()):
        files = by_category[category]
        print(f"\n📁 Category: {category.upper()}")
        print("-" * 100)
        print(f"{'Filename':<45} {'Duration':<12} {'Sample Rate':<12} {'Channels':<10} {'Status'}")
        print("-" * 100)
        
        for info in files:
            total_files += 1
            
            # Format duration
            if info['duration_sec'] is not None:
                duration_str = f"{info['duration_sec']:.2f} sec"
                total_duration += info['duration_sec']
            else:
                duration_str = "N/A"
            
            # Format sample rate
            sr_str = f"{info['sample_rate']} Hz" if info['sample_rate'] else "N/A"
            
            # Format channels
            ch_str = str(info['channels']) if info['channels'] else "N/A"
            
            # Status
            if info['error']:
                status = f"❌ ERROR"
                error_count += 1
            else:
                status = "✅ OK"
            
            # Print row
            filename_short = info['filename'][:43] + ".." if len(info['filename']) > 45 else info['filename']
            print(f"{filename_short:<45} {duration_str:<12} {sr_str:<12} {ch_str:<10} {status}")
            
            # Print error details if present
            if info['error']:
                print(f"  └─ Error: {info['error']}")
    
    # Print overall summary
    print("\n" + "=" * 100)
    print("📊 SUMMARY")
    print("=" * 100)
    print(f"Total files found:        {total_files}")
    print(f"Files with errors:        {error_count}")
    print(f"Files successfully read:  {total_files - error_count}")
    print(f"Total audio duration:     {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
    
    # Print category breakdown
    print(f"\nFiles per category:")
    for category in sorted(by_category.keys()):
        print(f"  • {category:<15}: {len(by_category[category])} files")
    
    # Check for duplicates
    print("\n" + "=" * 100)
    print("🔍 DUPLICATE DETECTION (by file hash)")
    print("=" * 100)
    
    duplicates = find_duplicates(file_info_list)
    
    if duplicates:
        print(f"\n⚠️  Found {len(duplicates)} set(s) of exact duplicate files:\n")
        for idx, (file_hash, filenames) in enumerate(duplicates.items(), 1):
            print(f"{idx}. Hash: {file_hash[:16]}...")
            for filename in filenames:
                print(f"   - {filename}")
            print()
    else:
        print("\n✅ No exact duplicate files detected (all files have unique content).")
    
    # Known related files (manual tracking)
    print("\n" + "=" * 100)
    print("🔗 KNOWN RELATED FILES (from same source)")
    print("=" * 100)
    print("""
These files are excerpts or versions of the same original recording.
They count as ONE independent source, not multiple sources:

  Source Group 1: "sample.mp3" and "alarm_clip.wav"
    └─ alarm_clip.wav was extracted from sample.mp3
    └─ Both from: [Add source URL when you download]
    └─ Counts as: 1 independent recording

  [Add more source groups here as you identify them]

To track new related files:
  1. Listen to the files
  2. Check if one is derived from another (excerpt, re-encoded, etc.)
  3. Add them to this section manually
""")
    
    # Count independent recordings
    print("\n" + "=" * 100)
    print("📈 INDEPENDENT RECORDING COUNT")
    print("=" * 100)
    
    # Manual count (you must update this as you identify source groups)
    source_groups = {
        'alarms': [
            ['sample.mp3', 'alarm_clip.wav']  # These are from the same source
        ],
        'sirens': [
            ['audiopapkin-medical-ambulance-siren-290716.mp3']
        ],
        'machinery': [
            ['freesound_community-industrial-machine-cycle-73890.mp3']
        ],
        'impacts': [
            ['floraphonic-metal-hit-10-193281.mp3']
        ]
    }
    
    print("\nIndependent sources per category:")
    total_independent = 0
    for category in sorted(source_groups.keys()):
        num_sources = len(source_groups[category])
        total_independent += num_sources
        print(f"  • {category:<15}: {num_sources} independent source(s)")
    
    print(f"\n✅ Total independent recordings: {total_independent}")
    print(f"✅ Total audio files:           {total_files}")
    print(f"\n💡 Recommendation: Aim for at least 20-50 independent recordings per category")
    print(f"   for meaningful training results.")
    
    print("\n" + "=" * 100)


def main():
    """Main entry point for the audit script."""
    
    # Get project root (where this script is located)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_root = os.path.join(script_dir, "dataset")
    
    print("\n🔍 Scanning audio dataset...")
    print(f"📂 Dataset location: {dataset_root}")
    
    # Scan the dataset
    file_info_list = scan_dataset(dataset_root)
    
    # Print summary report
    print_summary(file_info_list)
    
    print("\n✅ Audit complete!\n")


if __name__ == "__main__":
    main()

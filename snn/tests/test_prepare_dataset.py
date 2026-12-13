"""
snn/tests/test_prepare_dataset.py
=============================================================
Tests for scripts/dataset/prepare_dataset.py using ONLY temporary directories.
No real recordings, clips or manifests are touched.

Run from the project root:
    python -m unittest snn.tests.test_prepare_dataset -v
"""

import csv
import hashlib
import importlib.util
import os
import pathlib
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import soundfile as sf

# Load scripts/dataset/prepare_dataset.py directly by path (avoids sys.path hacks
# and unresolved static imports when snn/pyproject.toml is the project root).
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "dataset" / "prepare_dataset.py"
_spec = importlib.util.spec_from_file_location("prepare_dataset", _SCRIPT_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load prepare_dataset from {_SCRIPT_PATH}")
pd_mod = importlib.util.module_from_spec(_spec)
sys.modules["prepare_dataset"] = pd_mod
_spec.loader.exec_module(pd_mod)


# ---------------------------------------------------------------------------
# Helper: create a minimal synthetic WAV file
# ---------------------------------------------------------------------------

def make_wav(path: pathlib.Path, duration_sec: float = 3.0, sr: int = 44100) -> None:
    """Write a simple sine-wave WAV to path."""
    t      = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), signal, sr)


def make_unreadable(path: pathlib.Path) -> None:
    """Write a file that is not valid audio."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"THIS IS NOT AUDIO DATA")


# ---------------------------------------------------------------------------
# Base test class: redirects all paths into a temporary directory
# ---------------------------------------------------------------------------

class TempDirTest(unittest.TestCase):
    """Creates a fresh temp directory per test and patches module paths."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="snn_test_"))
        self.originals = self.tmp / "dataset" / "raw"
        self.prepared  = self.tmp / "dataset" / "processed"
        self.manifest  = self.tmp / "dataset" / "manifests" / "manifest.csv"

        # Patch all relevant module-level globals
        self._orig = {
            "PROJECT_ROOT":   pd_mod.PROJECT_ROOT,
            "ORIGINALS_DIR":  pd_mod.ORIGINALS_DIR,
            "PREPARED_DIR":   pd_mod.PREPARED_DIR,
            "MANIFEST_PATH":  pd_mod.MANIFEST_PATH,
        }
        pd_mod.PROJECT_ROOT  = self.tmp
        pd_mod.ORIGINALS_DIR = self.originals
        pd_mod.PREPARED_DIR  = self.prepared
        pd_mod.MANIFEST_PATH = self.manifest

    def tearDown(self):
        # Restore module globals
        for k, v in self._orig.items():
            setattr(pd_mod, k, v)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- convenience wrappers --

    def add_source(self, category: str, filename: str,
                   duration_sec: float = 3.0) -> pathlib.Path:
        """Create a synthetic WAV source file and return its path."""
        p = self.originals / category / filename
        make_wav(p, duration_sec=duration_sec, sr=44100)
        return p

    def run_preparation(self, dry_run=False):
        pd_mod.run(dry_run=dry_run)

    def load_manifest(self) -> list:
        return pd_mod.load_manifest()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDoubleRun(TempDirTest):
    """Running preparation twice must not duplicate rows or overwrite clips."""

    def test_idempotent(self):
        self.add_source("alarms", "bell.wav", duration_sec=5.0)

        self.run_preparation()
        rows_first = self.load_manifest()
        clips_first = set(r["clip_filename"] for r in rows_first
                          if r.get("status") == "saved")

        self.run_preparation()
        rows_second = self.load_manifest()
        clips_second = set(r["clip_filename"] for r in rows_second
                           if r.get("status") in ("saved", "skipped_exists"))

        self.assertEqual(len(rows_first), len(rows_second),
                         "Second run must not add duplicate manifest rows.")
        self.assertEqual(clips_first, clips_second,
                         "Clip set must be identical after two runs.")


class TestNewSourceAdded(TempDirTest):
    """Adding a new source file must add its clips without losing old entries."""

    def test_adds_new_without_losing_old(self):
        self.add_source("alarms", "first.wav", duration_sec=4.0)
        self.run_preparation()
        rows_before = self.load_manifest()
        old_ids = set(r["clip_id"] for r in rows_before)

        # Use a different frequency so the second file has a distinct hash
        p = self.originals / "alarms" / "second.wav"
        t = np.linspace(0, 4.0, int(44100 * 4.0), endpoint=False)
        signal = (0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)  # 880 Hz
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(p), signal, 44100)
        self.run_preparation()
        rows_after = self.load_manifest()
        new_ids = set(r["clip_id"] for r in rows_after)

        self.assertTrue(old_ids.issubset(new_ids),
                        "All original clip IDs must still be present.")
        self.assertGreater(len(new_ids), len(old_ids),
                           "New clips must have been added.")


class TestSameNameSources(TempDirTest):
    """Sources with identical filenames in different categories must not collide."""

    def test_no_filename_collision(self):
        self.add_source("alarms",  "sound.wav", duration_sec=3.0)
        self.add_source("impacts", "sound.wav", duration_sec=3.0)

        self.run_preparation()
        rows = self.load_manifest()

        alarm_clips  = [r["clip_filename"] for r in rows
                        if r["category"] == "alarms"  and r.get("status") == "saved"]
        impact_clips = [r["clip_filename"] for r in rows
                        if r["category"] == "impacts" and r.get("status") == "saved"]

        overlap = set(alarm_clips) & set(impact_clips)
        self.assertEqual(len(overlap), 0,
                         f"Clip filenames overlapped: {overlap}")


class TestUnreadableFile(TempDirTest):
    """An unreadable file must be reported without stopping other processing."""

    def test_continues_after_bad_file(self):
        make_unreadable(self.originals / "alarms" / "corrupt.wav")
        self.add_source("alarms", "good.wav", duration_sec=4.0)

        # Must not raise an exception
        self.run_preparation()

        rows = self.load_manifest()
        statuses = [r["status"] for r in rows]

        self.assertIn("skipped_error", statuses,
                      "Corrupt file must produce a skipped_error row.")
        self.assertIn("saved", statuses,
                      "Good file must still produce saved rows.")


class TestShortRecordingPadded(TempDirTest):
    """A recording shorter than 2 seconds must be padded and manifest must say so."""

    def test_padding_reported(self):
        self.add_source("impacts", "short.wav", duration_sec=1.0)

        self.run_preparation()
        rows = self.load_manifest()
        padded_rows = [r for r in rows if r.get("padded") == "TRUE"]

        self.assertGreater(len(padded_rows), 0,
                           "At least one clip should be marked padded.")
        for r in padded_rows:
            self.assertGreater(float(r.get("pad_sec", 0)), 0,
                               "pad_sec must be > 0 for padded clips.")


class TestAtomicManifestWrite(TempDirTest):
    """
    If the manifest write is interrupted (simulated), the previous manifest
    must still be intact.
    """

    def test_original_preserved_on_write_failure(self):
        self.add_source("alarms", "bell.wav", duration_sec=4.0)
        self.run_preparation()

        rows_before = self.load_manifest()
        content_before = self.manifest.read_text(encoding="utf-8")

        # Simulate a failed write by patching shutil.move to raise
        import unittest.mock as mock
        with mock.patch("shutil.move", side_effect=OSError("simulated disk full")):
            try:
                self.add_source("alarms", "bell2.wav", duration_sec=4.0)
                self.run_preparation()
            except OSError:
                pass  # expected

        # The original manifest must still be present and unchanged
        self.assertTrue(self.manifest.exists(),
                        "manifest.csv must still exist after failed write.")
        content_after = self.manifest.read_text(encoding="utf-8")
        self.assertEqual(content_before, content_after,
                         "manifest.csv content must be unchanged after failed write.")


class TestSourceGroupField(TempDirTest):
    """Known source group must appear in the manifest; unknowns stay 'unknown'."""

    def test_known_group_recorded(self):
        # Use the real known hashes by writing files with the matching content.
        # Instead, test the lookup function directly.
        known_hash = "fb6b1fff76dd873bc57b39df6e07c7a74f351438cbce1be43b069a6ebd80aff0"
        result = pd_mod.source_group_for(known_hash)
        self.assertEqual(result, "alarm_sample_group")

    def test_unknown_hash_returns_unknown(self):
        fake_hash = "0000000000000000000000000000000000000000000000000000000000000000"
        result = pd_mod.source_group_for(fake_hash)
        self.assertEqual(result, "unknown")

    def test_manifest_has_source_group_column(self):
        self.add_source("sirens", "wail.wav", duration_sec=4.0)
        self.run_preparation()
        rows = self.load_manifest()
        self.assertTrue(all("source_group" in r for r in rows),
                        "Every manifest row must have a source_group field.")

    def test_unknown_sources_not_asserted_independent(self):
        self.add_source("machinery", "engine.wav", duration_sec=4.0)
        self.run_preparation()
        rows = self.load_manifest()
        for r in rows:
            if r.get("category") == "machinery":
                self.assertEqual(r.get("source_group"), "unknown",
                    "A newly added source must be 'unknown' until confirmed.")


class TestManifestBackup(TempDirTest):
    """A timestamped backup must be created before the manifest is updated."""

    def test_backup_created(self):
        self.add_source("alarms", "first.wav", duration_sec=4.0)
        self.run_preparation()
        # Second run should create a backup of the first manifest
        self.add_source("alarms", "second.wav", duration_sec=4.0)
        self.run_preparation()
        backups = list((self.manifest.parent / "backups").glob("manifest_backup_*.csv"))
        self.assertGreater(len(backups), 0,
                           "At least one backup file must be created.")


class TestClipIDUniqueness(TempDirTest):
    """Every clip in the manifest must have a unique clip_id."""

    def test_clip_ids_are_unique(self):
        self.add_source("alarms",  "sound_a.wav", duration_sec=6.0)
        self.add_source("impacts", "sound_a.wav", duration_sec=6.0)
        self.run_preparation()
        rows = self.load_manifest()
        ids = [r["clip_id"] for r in rows if r.get("clip_id")]
        self.assertEqual(len(ids), len(set(ids)),
                         "clip_id values must all be unique.")


class TestDryRunWritesNothing(TempDirTest):
    """Dry-run must not create any files or modify the manifest."""

    def test_no_files_written(self):
        self.add_source("sirens", "howl.wav", duration_sec=4.0)
        self.run_preparation(dry_run=True)

        # No clip files should exist
        for cat in pd_mod.CATEGORIES:
            d = self.prepared / cat
            if d.exists():
                wavs = list(d.glob("*.wav"))
                self.assertEqual(len(wavs), 0,
                    f"Dry-run must not write any clips (found {len(wavs)} in {cat}).")

        # Manifest must not exist
        self.assertFalse(self.manifest.exists(),
                         "Dry-run must not create a manifest file.")


if __name__ == "__main__":
    unittest.main(verbosity=2)

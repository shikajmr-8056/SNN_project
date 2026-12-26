"""Physical Pico 2 W 4-ch USB capture & labeling utility for mobile-phone playback domain adaptation."""

import argparse
import csv
import hashlib
import pathlib
import sys
import time
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.localization.array_360 import ArrayLocalizer360
from acoustic_snn.preprocessing.pipeline_transform import compute_rms_dbfs, prepare_audio_window
from acoustic_snn.utils.config import SAMPLE_RATE, TARGET_SAMPLES
from backend.app.devices.transports.pico_usb import PicoUsbCdcTransport


PLAYBACK_ROOT = ROOT / "dataset" / "pico_playback"
PLAYBACK_MANIFEST = ROOT / "dataset" / "manifests" / "pico_playback_manifest.csv"

MANIFEST_FIELDS = [
    "clip_id",
    "raw_4ch_relpath",
    "mono_clip_relpath",
    "mode",
    "target_class",
    "subclass",
    "machine_type",
    "machine_condition",
    "source_id",
    "source_group",
    "volume_tag",
    "distance_m",
    "azimuth_deg",
    "rms_dbfs_80hz",
    "peak_abs",
    "clipped",
    "crc_errors",
    "dropped_packets",
    "recorded_at",
    "notes",
]


def _append_manifest_rows(rows: list[dict], manifest_path: pathlib.Path = PLAYBACK_MANIFEST) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    exists = manifest_path.is_file() and manifest_path.stat().st_size > 0
    with open(manifest_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        if not exists:
            w.writeheader()
        w.writerows(rows)


def record_and_process_take(
    port: str,
    baudrate: int,
    duration_sec: float,
    mode: str,
    label: str,
    subclass: str,
    source_id: str,
    machine_type: str = "",
    machine_condition: str = "",
    volume_tag: str = "medium",
    distance_m: float = 0.5,
    azimuth_deg: str = "unknown",
    notes: str = "",
) -> dict:
    """Capture 4-ch SNNA PCM from Pico USB, run diagnostics + beamforming + 80 Hz HPF, and log to manifest."""
    transport = PicoUsbCdcTransport(port=port, baudrate=baudrate)
    chunks: list[np.ndarray] = []
    errors: list[str] = []

    def _on_audio(arr: np.ndarray) -> None:
        chunks.append(np.asarray(arr, dtype=np.float32))

    print(f"Connecting to {port} @ {baudrate} baud. Play labeled '{label}' audio for {duration_sec:.1f}s...", flush=True)
    transport.start(_on_audio, lambda err: errors.append(err))
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_sec:
            if errors:
                raise RuntimeError(errors[-1])
            time.sleep(0.1)
        diag = transport.diagnostics()
    finally:
        transport.stop()

    if not chunks:
        raise RuntimeError(f"No audio packets received from {port}.")

    mc = np.concatenate(chunks, axis=0)
    src_sr = int(transport.sample_rate or SAMPLE_RATE)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_src = "".join(c if c.isalnum() or c in "-_" else "_" for c in source_id)
    take_tag = f"{stamp}_{safe_src}"

    raw_dir = PLAYBACK_ROOT / "raw_4ch" / mode / label
    proc_dir = PLAYBACK_ROOT / "processed" / mode / label
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    raw_wav_path = raw_dir / f"{take_tag}_4ch.wav"
    sf.write(str(raw_wav_path), mc, src_sr)

    # Apply the exact live pipeline path: localization -> steered beamform_mono -> 80 Hz drift HPF -> 16 kHz mono
    loc = ArrayLocalizer360()
    sos = butter(4, 80.0, btype="high", fs=float(src_sr), output="sos")
    hop = max(int(round(src_sr * 1.0)), 1)
    win_len = max(int(round(src_sr * 2.0)), 1)

    saved_rows: list[dict] = []
    clip_idx = 0
    for s0 in range(0, max(1, mc.shape[0] - win_len + 1), hop):
        seg = mc[s0 : s0 + win_len]
        est = loc.localize(seg, src_sr)
        bf = loc.beamform_mono(seg, src_sr, est.azimuth_deg, est.confidence, est.steered_range_m)
        bf_hp = sosfilt(sos, bf).astype(np.float32)
        mono_16k = prepare_audio_window(bf_hp, src_sr, SAMPLE_RATE, TARGET_SAMPLES)
        rms_db = compute_rms_dbfs(mono_16k)
        peak_abs = float(np.max(np.abs(seg)))
        clipped = peak_abs >= 0.98

        clip_path = proc_dir / f"{take_tag}_c{clip_idx:02d}.wav"
        sf.write(str(clip_path), mono_16k, SAMPLE_RATE)

        cid_hash = hashlib.sha256(f"{take_tag}_{clip_idx}".encode()).hexdigest()[:10]
        saved_rows.append({
            "clip_id": f"pb_{cid_hash}",
            "raw_4ch_relpath": raw_wav_path.relative_to(ROOT).as_posix(),
            "mono_clip_relpath": clip_path.relative_to(ROOT).as_posix(),
            "mode": mode,
            "target_class": label,
            "subclass": subclass,
            "machine_type": machine_type,
            "machine_condition": machine_condition,
            "source_id": source_id,
            "source_group": f"pico_pb_{safe_src}",
            "volume_tag": volume_tag,
            "distance_m": distance_m,
            "azimuth_deg": azimuth_deg if azimuth_deg != "auto" else (str(est.azimuth_deg) if est.azimuth_deg is not None else "unknown"),
            "rms_dbfs_80hz": round(rms_db, 2),
            "peak_abs": round(peak_abs, 4),
            "clipped": "TRUE" if clipped else "FALSE",
            "crc_errors": diag.get("crc_errors", 0),
            "dropped_packets": diag.get("dropped_packets", 0),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "notes": notes,
        })
        clip_idx += 1

    _append_manifest_rows(saved_rows)
    summary = {
        "raw_4ch": raw_wav_path.relative_to(ROOT).as_posix(),
        "clips_saved": len(saved_rows),
        "crc_errors": diag.get("crc_errors", 0),
        "dropped_packets": diag.get("dropped_packets", 0),
        "mean_rms_dbfs": round(float(np.mean([r["rms_dbfs_80hz"] for r in saved_rows])), 2) if saved_rows else -120.0,
        "any_clipped": any(r["clipped"] == "TRUE" for r in saved_rows),
        "manifest": PLAYBACK_MANIFEST.relative_to(ROOT).as_posix(),
    }
    print("Capture summary:", summary, flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture labeled 4-ch Pico playback recordings & update manifest.")
    ap.add_argument("--port", default="COM13")
    ap.add_argument("--baudrate", type=int, default=115200)
    ap.add_argument("--duration", type=float, default=10.0, help="Capture duration in seconds.")
    ap.add_argument("--mode", required=True, choices=["priority", "machine"])
    ap.add_argument("--label", required=True, help="alarm|siren|background (priority) OR normal|abnormal (machine)")
    ap.add_argument("--subclass", default="", help="e.g. ambulance_siren, car_horn, engine, fan_normal")
    ap.add_argument("--source-id", required=True, help="Unique recording/video/track ID to group splits cleanly.")
    ap.add_argument("--machine-type", default="", help="fan or pump (required if mode=machine)")
    ap.add_argument("--machine-condition", default="", help="normal or abnormal (required if mode=machine)")
    ap.add_argument("--volume", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--distance-m", type=float, default=0.5)
    ap.add_argument("--azimuth", default="auto", help="Expected degrees or 'auto'")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    if args.mode == "machine" and (args.machine_type not in ("fan", "pump") or args.label not in ("normal", "abnormal")):
        ap.error("--mode machine requires --machine-type fan|pump and --label normal|abnormal")

    record_and_process_take(
        port=args.port,
        baudrate=args.baudrate,
        duration_sec=args.duration,
        mode=args.mode,
        label=args.label,
        subclass=args.subclass or args.label,
        source_id=args.source_id,
        machine_type=args.machine_type,
        machine_condition=args.machine_condition or (args.label if args.mode == "machine" else ""),
        volume_tag=args.volume,
        distance_m=args.distance_m,
        azimuth_deg=args.azimuth,
        notes=args.notes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

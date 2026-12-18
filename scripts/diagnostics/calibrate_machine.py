"""CLI tool to calibrate a normal acoustic baseline profile for Mode 2 machinery (`fan` or `pump`)."""

import argparse
import json
import pathlib
import sys
import time
import numpy as np
import soundfile as sf
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.inference.machinery_baseline import fit_normal_baseline
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import NormalizationStats, prepare_audio_window
from acoustic_snn.utils.config import MACHINERY_BASELINE_DIR, MACHINERY_SNN_MODELS_DIR, SAMPLE_RATE, TARGET_SAMPLES


def _load_wav_windows(wav_dir: pathlib.Path, max_clips: int = 40) -> list[np.ndarray]:
    clips: list[np.ndarray] = []
    for p in sorted(wav_dir.glob("*.wav")):
        sig, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if sig.ndim == 2:
            sig = sig.mean(axis=1)
        win = prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES)
        clips.append(win)
        if len(clips) >= max_clips:
            break
    return clips


def _capture_mic_windows(seconds: float = 16.0, device_id: int | None = None) -> list[np.ndarray]:
    import sounddevice as sd

    total_samples = int(round(seconds * SAMPLE_RATE))
    print(f"Recording {seconds:.1f}s of NORMAL machine operation via sounddevice (device={device_id})...", flush=True)
    rec = sd.rec(total_samples, samplerate=SAMPLE_RATE, channels=1, dtype="float32", device=device_id)
    sd.wait()
    mono = rec.reshape(-1)
    hop = TARGET_SAMPLES // 2
    windows = []
    for s0 in range(0, max(1, len(mono) - TARGET_SAMPLES + 1), hop):
        windows.append(mono[s0 : s0 + TARGET_SAMPLES].copy())
    return windows


def _capture_pico_windows(port: str, baudrate: int = 115200, seconds: float = 16.0) -> list[np.ndarray]:
    from backend.app.devices.transports.pico_usb import PicoUsbCdcTransport
    from acoustic_snn.localization.array_360 import ArrayLocalizer360
    from scipy.signal import butter, sosfilt

    transport = PicoUsbCdcTransport(port=port, baudrate=baudrate)
    buf: list[np.ndarray] = []
    errors: list[str] = []

    def _on_audio(chunk: np.ndarray) -> None:
        buf.append(np.asarray(chunk, dtype=np.float32))

    transport.start(_on_audio, lambda err: errors.append(err))
    try:
        t0 = time.monotonic()
        print(f"Capturing {seconds:.1f}s of NORMAL machine operation from Pico USB ({port})...", flush=True)
        while time.monotonic() - t0 < seconds:
            if errors:
                raise RuntimeError(errors[-1])
            time.sleep(0.1)
    finally:
        transport.stop()
    if not buf:
        return []
    mc = np.concatenate(buf, axis=0)
    loc = ArrayLocalizer360()
    sos = butter(4, 80.0, btype="high", fs=float(SAMPLE_RATE), output="sos")
    mono = sosfilt(sos, loc.beamform_mono(mc, SAMPLE_RATE)).astype(np.float32)
    hop = TARGET_SAMPLES // 2
    return [mono[s0 : s0 + TARGET_SAMPLES].copy() for s0 in range(0, max(1, len(mono) - TARGET_SAMPLES + 1), hop)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate Mode 2 normal acoustic baseline profile.")
    ap.add_argument("--machine", required=True, choices=["fan", "pump"], help="Supported Mode 2 machine profile.")
    ap.add_argument("--label", default="", help="Optional human-readable unit label.")
    ap.add_argument("--wav-dir", type=pathlib.Path, default=None, help="Directory of normal .wav recordings.")
    ap.add_argument("--com-port", default="", help="Optional Pico USB serial port (e.g. COM13).")
    ap.add_argument("--seconds", type=float, default=16.0, help="Live recording duration in seconds.")
    ap.add_argument("--mic-device-id", type=int, default=None, help="Optional laptop mic device index.")
    args = ap.parse_args()

    mdir = MACHINERY_SNN_MODELS_DIR / args.machine
    if not (mdir / "weights.pt").is_file():
        print(f"ERROR: Trained Mode 2 SNN weights not found at {mdir}", file=sys.stderr)
        return 1

    meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
    mc = meta["model_config"]
    stats = NormalizationStats.from_dict(meta["normalization"])
    rate_scale = float((meta.get("decision_thresholds") or {}).get("rate_logit_scale", 4.0))

    net = SpikingConvClassifier(
        in_channels=int(mc["in_channels"]),
        hidden_channels=int(mc["hidden_channels"]),
        output_size=int(mc["output_size"]),
        beta=float(mc.get("beta", 0.85)),
    )
    net.load_state_dict(torch.load(mdir / "weights.pt", map_location="cpu", weights_only=True))
    net.eval()

    if args.wav_dir is not None:
        clips = _load_wav_windows(args.wav_dir)
    elif args.com_port:
        clips = _capture_pico_windows(args.com_port, seconds=args.seconds)
    else:
        clips = _capture_mic_windows(seconds=args.seconds, device_id=args.mic_device_id)

    if len(clips) < 2:
        print(f"ERROR: Captured only {len(clips)} 2s window(s); need at least 2 windows.", file=sys.stderr)
        return 2

    profile = fit_normal_baseline(
        machine_type=args.machine,
        net=net,
        stats=stats,
        normal_clips=clips,
        rate_scale=rate_scale,
        k_sigma=2.3,
        supervised_blend=0.20,
        machine_label=args.label or f"{args.machine} (calibrated)",
    )
    out = profile.save(MACHINERY_BASELINE_DIR)
    print(
        f"Saved {args.machine} normal baseline ({profile.num_calibration_clips} windows, "
        f"normal_rms={profile.normal_rms_median:.1f} dBFS, dist_thr={profile.dist_threshold:.3f}) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

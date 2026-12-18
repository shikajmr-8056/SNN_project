"""Standalone P0/P1 physical hardware validation, mic identification, and direction calibration for Pico COM13."""

import argparse
import json
import pathlib
import struct
import sys
import time
import wave
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt
import serial

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "snn" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from acoustic_snn.localization.array_360 import ArrayLocalizer360  # noqa: E402
from acoustic_snn.utils.config import ARRAY_MIC_COORDS_M, SPEED_OF_SOUND  # noqa: E402
from backend.app.devices.protocols.usb_audio import (  # noqa: E402
    HEADER_FMT,
    HEADER_SIZE,
    MAGIC,
    PROTOCOL_VERSION,
    TRAILER_FMT,
    TRAILER_SIZE,
    crc16_ccitt,
)
from backend.app.devices.transports.pico_usb import list_serial_ports  # noqa: E402


def _write_wav_int16(path: pathlib.Path, data_i16: np.ndarray, sample_rate: int, channels: int) -> None:
    arr = np.asarray(data_i16, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes(order="C"))


def capture_raw_packets(port: str, baud: int, duration_sec: float) -> tuple[np.ndarray, int, dict]:
    available = [p.port for p in list_serial_ports()]
    if port not in available:
        raise RuntimeError(f"Serial port {port} not found. Available ports: {available}")

    raw_capture = bytearray()
    ser = serial.Serial(port=port, baudrate=baud, timeout=0.05)
    t_start = time.perf_counter()
    try:
        ser.reset_input_buffer()
        deadline = t_start + duration_sec
        while time.perf_counter() < deadline:
            waiting = getattr(ser, "in_waiting", 0) or 0
            chunk = ser.read(max(4096, waiting))
            if chunk:
                raw_capture.extend(chunk)
    finally:
        elapsed = time.perf_counter() - t_start
        ser.close()

    buf = bytearray(raw_capture)
    crc_errors = 0
    sync_losses = 0
    bad_headers = 0
    dropped_packets = 0
    last_seq: int | None = None
    sample_rate = 16000
    pcm_chunks: list[np.ndarray] = []
    packets_meta: list[dict] = []

    while len(buf) >= HEADER_SIZE + TRAILER_SIZE:
        idx = buf.find(MAGIC)
        if idx < 0:
            if len(buf) > 3:
                sync_losses += 1
            break
        if idx > 0:
            sync_losses += 1
            del buf[:idx]
            if len(buf) < HEADER_SIZE + TRAILER_SIZE:
                break

        _, ver, ch, sr, seq, frames, flags = struct.unpack_from(HEADER_FMT, buf, 0)
        if ver != PROTOCOL_VERSION or ch < 1 or ch > 8 or sr < 8000 or frames < 1 or frames > 2048:
            bad_headers += 1
            del buf[:1]
            continue

        payload_bytes = ch * frames * 2
        total_len = HEADER_SIZE + payload_bytes + TRAILER_SIZE
        if len(buf) < total_len:
            break

        crc_exp, hw_status = struct.unpack_from(TRAILER_FMT, buf, HEADER_SIZE + payload_bytes)
        if crc16_ccitt(buf[: HEADER_SIZE + payload_bytes]) != crc_exp:
            crc_errors += 1
            del buf[:1]
            continue

        raw_payload = bytes(buf[HEADER_SIZE : HEADER_SIZE + payload_bytes])
        del buf[:total_len]
        pcm = np.frombuffer(raw_payload, dtype="<i2").reshape(frames, ch).copy()
        pcm_chunks.append(pcm)
        sample_rate = sr

        if last_seq is not None:
            exp_seq = (last_seq + 1) & 0xFFFFFFFF
            if seq != exp_seq:
                gap = (seq - exp_seq) & 0xFFFFFFFF
                if gap < 10000:
                    dropped_packets += gap
        last_seq = seq
        packets_meta.append({"seq": int(seq), "frames": int(frames), "flags": int(flags), "hw_status": int(hw_status)})

    if not pcm_chunks:
        raise RuntimeError(
            f"Captured {len(raw_capture)} raw bytes from {port} in {elapsed:.2f}s, "
            f"decoded 0 SNNA packets (sync_losses={sync_losses}, crc_errors={crc_errors})."
        )

    pcm_all = np.concatenate(pcm_chunks, axis=0)
    transport_meta = {
        "capture_window_sec": round(elapsed, 3),
        "raw_bytes_received": len(raw_capture),
        "packets_decoded": len(packets_meta),
        "sample_rate_hz": sample_rate,
        "channels": int(pcm_all.shape[1]),
        "frames_decoded": int(pcm_all.shape[0]),
        "effective_sample_rate_hz": round(pcm_all.shape[0] / max(elapsed, 1e-6), 1),
        "measured_throughput_kb_per_sec": round((len(raw_capture) / 1024.0) / max(elapsed, 1e-6), 2),
        "crc_errors": crc_errors,
        "sync_losses": sync_losses,
        "bad_headers": bad_headers,
        "dropped_packets": dropped_packets,
        "packet_flags": {
            "dma_drop_pkts": sum(1 for m in packets_meta if m["flags"] & (1 << 1)),
            "clip_m1_pkts": sum(1 for m in packets_meta if m["flags"] & (1 << 2)),
            "clip_m2_pkts": sum(1 for m in packets_meta if m["flags"] & (1 << 3)),
            "clip_m3_pkts": sum(1 for m in packets_meta if m["flags"] & (1 << 4)),
            "clip_m4_pkts": sum(1 for m in packets_meta if m["flags"] & (1 << 5)),
        },
    }
    return pcm_all, sample_rate, transport_meta


def compute_pair_gcc_lags(bp_audio: np.ndarray, sample_rate: int) -> tuple[list[dict], dict]:
    """Compute sub-sample parabolic GCC-PHAT lags & loop-closure residuals on 6 pairs."""
    n_ch = bp_audio.shape[1]
    n = bp_audio.shape[0]
    win = np.hanning(n)[:, None]
    n_fft = int(2 ** np.ceil(np.log2(max(n, 512))))
    specs = np.fft.rfft(bp_audio * win, n=n_fft, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    mask = (freqs >= 220.0) & (freqs <= min(6800.0, 0.48 * sample_rate))
    mid = n_fft // 2

    pairs_out: list[dict] = []
    tau_map: dict[tuple[int, int], float] = {}
    max_lag_idx = int(np.ceil(0.002 * sample_rate)) + 2

    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            cross = np.zeros(specs.shape[0], dtype=np.complex128)
            raw_c = np.conj(specs[mask, i]) * specs[mask, j]
            mag = np.abs(raw_c)
            cross[mask] = raw_c / (mag + max(float(np.mean(mag)) * 0.05, 1e-9))
            cc = np.fft.fftshift(np.fft.irfft(cross, n=n_fft)) * (float(n_fft) / max(int(np.sum(mask)), 1))

            lo, hi = mid - max_lag_idx, mid + max_lag_idx + 1
            w = cc[lo:hi]
            pk = int(np.argmax(w))
            delta = 0.0
            if 0 < pk < len(w) - 1:
                denom = 2.0 * (float(w[pk - 1]) - 2.0 * float(w[pk]) + float(w[pk + 1]))
                if abs(denom) > 1e-12:
                    delta = float(np.clip((float(w[pk - 1]) - float(w[pk + 1])) / denom, -0.5, 0.5))
            lag_samp = float(pk - max_lag_idx) + delta
            lag_us = lag_samp * 1e6 / float(sample_rate)
            tau_map[(i, j)] = lag_us

            # Simple lag-0 Pearson & peak xcorr on AC-coupled bp_audio
            a = bp_audio[:, i]
            b = bp_audio[:, j]
            na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            lag0 = float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

            pairs_out.append({
                "pair": f"ch{i}-ch{j}",
                "lag0_bp_pearson": round(lag0, 4),
                "gcc_phat_peak": round(float(w[pk]), 4),
                "lag_samples": round(lag_samp, 3),
                "lag_us": round(lag_us, 1),
                "duplicate_suspect": bool(abs(lag0) > 0.999 and np.allclose(a[:1000], b[:1000], atol=1e-4)),
            })

    # Triangle closure residuals (in ideally coherent plane wave: tau_ij + tau_jk - tau_ik == 0)
    closure = {
        "loop_013_us": round(tau_map[(0, 1)] + tau_map[(1, 3)] - tau_map[(0, 3)], 1),
        "loop_023_us": round(tau_map[(0, 2)] + tau_map[(2, 3)] - tau_map[(0, 3)], 1),
        "loop_012_us": round(tau_map[(0, 1)] + tau_map[(1, 2)] - tau_map[(0, 2)], 1),
        "loop_123_us": round(tau_map[(1, 2)] + tau_map[(2, 3)] - tau_map[(1, 3)], 1),
    }
    return pairs_out, closure


def analyze_and_export(pcm_all: np.ndarray, sample_rate: int, transport_meta: dict, out_dir: pathlib.Path, port: str, baud: int) -> dict:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames, n_ch = pcm_all.shape
    float_all = pcm_all.astype(np.float64) / 32768.0
    ac_all = float_all - np.mean(float_all, axis=0, keepdims=True)
    sos_bp = butter(4, [220.0, min(6800.0, 0.45 * sample_rate)], btype="band", fs=float(sample_rate), output="sos")
    bp_all = sosfiltfilt(sos_bp, ac_all, axis=0)

    interleaved_wav = out_dir / "raw_4ch_interleaved.wav"
    _write_wav_int16(interleaved_wav, pcm_all, sample_rate, n_ch)
    mono_wavs: list[str] = []
    for c in range(n_ch):
        p = out_dir / f"mic{c + 1}_ch{c}.wav"
        _write_wav_int16(p, pcm_all[:, c : c + 1], sample_rate, 1)
        mono_wavs.append(str(p.relative_to(ROOT)))

    spec_n = min(n_frames, sample_rate * 4)
    freqs = np.fft.rfftfreq(spec_n, d=1.0 / sample_rate)
    win = np.hanning(spec_n)
    spectra_db: list[np.ndarray] = []
    ch_stats: list[dict] = []

    for c in range(n_ch):
        xi16 = pcm_all[:, c]
        xf = float_all[:, c]
        xac = ac_all[:, c]
        xbp = bp_all[:, c]

        rms_raw = float(np.sqrt(np.mean(xf**2)))
        rms_bp = float(np.sqrt(np.mean(xbp**2)))
        rms_bp_db = float(20.0 * np.log10(max(rms_bp, 1e-12)))
        dc_i16 = float(np.mean(xi16))
        peak_raw = int(np.max(np.abs(xi16)))
        clip_cnt = int(np.sum((xi16 >= 32767) | (xi16 <= -32768)))

        fft_ac = np.abs(np.fft.rfft(xac[:spec_n] * win)) / (spec_n / 2.0)
        fft_bp = np.abs(np.fft.rfft(xbp[:spec_n] * win)) / (spec_n / 2.0)
        spectra_db.append(20.0 * np.log10(np.maximum(fft_ac, 1e-7)))

        pk_ac_hz = float(freqs[int(np.argmax(fft_ac[1:]) + 1)]) if len(fft_ac) > 1 else 0.0
        pk_bp_hz = float(freqs[int(np.argmax(fft_bp[1:]) + 1)]) if len(fft_bp) > 1 else 0.0

        ch_stats.append({
            "channel": c,
            "label": f"MIC {c + 1} (ch{c})",
            "dc_offset_int16": round(dc_i16, 2),
            "rms_raw_norm": round(rms_raw, 5),
            "rms_bp_220_6800_norm": round(rms_bp, 5),
            "rms_bp_220_6800_dbfs": round(rms_bp_db, 2),
            "peak_abs_int16": peak_raw,
            "clipped_samples": clip_cnt,
            "unique_vals_in_first_1s": int(len(np.unique(xi16[: min(n_frames, sample_rate)]))),
            "dominant_hz_ac": round(pk_ac_hz, 2),
            "dominant_hz_bp": round(pk_bp_hz, 2),
        })

    # Active 0.5 s slice for coherent pair lag + ArrayLocalizer360 check
    seg_len = min(n_frames, max(int(0.5 * sample_rate), 512))
    best_off, best_e = 0, -1.0
    for off in range(0, max(1, n_frames - seg_len + 1), max(seg_len // 4, 256)):
        e = float(np.mean(bp_all[off : off + seg_len] ** 2))
        if e > best_e:
            best_e = e
            best_off = off
    pair_gcc, closure = compute_pair_gcc_lags(bp_all[best_off : best_off + seg_len], sample_rate)

    localizer = ArrayLocalizer360()
    loc_est = localizer.localize(float_all[best_off : best_off + seg_len].astype(np.float32), sample_rate)

    # Waveforms (raw vs 220-6800 Hz bandpass 50ms zoom)
    fig, axes = plt.subplots(n_ch, 2, figsize=(13, 8), constrained_layout=True)
    t_full = np.arange(n_frames) / sample_rate
    step = max(1, n_frames // 4000)
    z_len = min(int(0.05 * sample_rate), n_frames - best_off)
    t_zoom = (np.arange(best_off, best_off + z_len) / sample_rate) * 1000.0
    for c in range(n_ch):
        axes[c, 0].plot(t_full[::step], bp_all[::step, c], lw=0.6)
        axes[c, 0].set_title(f"MIC {c + 1} Bandpass 220-6800 Hz (RMS={ch_stats[c]['rms_bp_220_6800_dbfs']} dBFS)")
        axes[c, 0].set_ylabel("Norm")
        axes[c, 0].grid(True, alpha=0.3)

        axes[c, 1].plot(t_zoom, bp_all[best_off : best_off + z_len, c], lw=0.9, color="tab:orange")
        axes[c, 1].set_title(f"MIC {c + 1} Active 50 ms Slice (DC={ch_stats[c]['dc_offset_int16']})")
        axes[c, 1].grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (ms)")
    waveform_plot = out_dir / "waveforms_4ch.png"
    fig.savefig(waveform_plot, dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(n_ch, 2, figsize=(13, 8), constrained_layout=True)
    low_mask = freqs <= 300.0
    for c in range(n_ch):
        axes[c, 0].plot(freqs, spectra_db[c], lw=0.8)
        axes[c, 0].set_title(f"MIC {c + 1} Spectrum (BP peak={ch_stats[c]['dominant_hz_bp']} Hz)")
        axes[c, 0].set_ylabel("dBFS")
        axes[c, 0].set_ylim(-110, 0)
        axes[c, 0].grid(True, alpha=0.3)

        axes[c, 1].plot(freqs[low_mask], spectra_db[c][low_mask], lw=1.0, color="tab:red")
        axes[c, 1].set_title(f"MIC {c + 1} Subsonic Diagnostic (0-300 Hz)")
        axes[c, 1].set_ylim(-110, 0)
        axes[c, 1].grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Frequency (Hz)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    spectrum_plot = out_dir / "spectra_4ch.png"
    fig.savefig(spectrum_plot, dpi=140)
    plt.close(fig)

    report = {
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "port": port,
        "baudrate": baud,
        **transport_meta,
        "exports": {
            "interleaved_wav": str(interleaved_wav.relative_to(ROOT)),
            "mono_wavs": mono_wavs,
            "waveform_plot": str(waveform_plot.relative_to(ROOT)),
            "spectrum_plot": str(spectrum_plot.relative_to(ROOT)),
        },
        "channel_stats": ch_stats,
        "pair_gcc_phat_active_slice": pair_gcc,
        "triangle_closure_residuals_us": closure,
        "localization_estimate_active_slice": {
            "azimuth_deg": loc_est.azimuth_deg,
            "uncertainty_deg": loc_est.uncertainty_deg,
            "confidence": loc_est.confidence,
            "peak_coherence": loc_est.peak_coherence,
            "steered_range_m": loc_est.steered_range_m,
            "peak_to_sidelobe": loc_est.peak_to_sidelobe,
            "fit_agreement": loc_est.fit_agreement,
            "pair_lags_us": loc_est.pair_lags_us,
        },
    }
    (out_dir / "diagnostics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_mic_identification(port: str, baud: int, step_sec: float = 3.0) -> None:
    """Interactive corner-by-corner tap test to verify MIC 1..4 channel mapping."""
    corners = [
        ("MIC 1 (expected ch0)", "Front-Left"),
        ("MIC 2 (expected ch1)", "Front-Right"),
        ("MIC 3 (expected ch2)", "Rear-Left"),
        ("MIC 4 (expected ch3)", "Rear-Right"),
    ]
    print("\n=== MICROPHONE CHANNEL IDENTIFICATION PROCEDURE ===")
    print("Speak or tap gently ~3 cm above the prompted corner during each window.\n")
    for idx, (label, pos) in enumerate(corners):
        input(f"Press ENTER, then tap/speak close to {label} [{pos}] for {step_sec:.0f}s...")
        pcm, sr, _ = capture_raw_packets(port, baud, step_sec)
        x = pcm.astype(np.float64) / 32768.0
        sos = butter(4, [250.0, min(6800.0, 0.45 * sr)], btype="band", fs=float(sr), output="sos")
        bp = sosfiltfilt(sos, x - np.mean(x, axis=0, keepdims=True), axis=0)
        dbs = [round(20.0 * np.log10(max(float(np.sqrt(np.mean(bp[:, c] ** 2))), 1e-12)), 2) for c in range(4)]
        loudest = int(np.argmax(dbs))
        status = "MATCH" if loudest == idx else f"MISMATCH (expected ch{idx}, loudest=ch{loudest})"
        print(f"  -> {label} [{pos}] BP dBFS = {dbs} | loudest = ch{loudest} [{status}]\n")


def run_direction_calibration(port: str, baud: int, true_deg: float, duration_sec: float = 3.0) -> dict:
    """Capture 3s at a known true azimuth and compare measured pair delays & SRP-PHAT output."""
    pcm, sr, tmeta = capture_raw_packets(port, baud, duration_sec)
    x = (pcm.astype(np.float64) / 32768.0).astype(np.float32)
    sos = butter(4, [220.0, min(6800.0, 0.45 * sr)], btype="band", fs=float(sr), output="sos")
    bp = sosfiltfilt(sos, x - np.mean(x, axis=0, keepdims=True), axis=0)
    pair_gcc, closure = compute_pair_gcc_lags(bp, sr)

    rad = np.deg2rad(true_deg)
    u = np.array([np.sin(rad), np.cos(rad)], dtype=np.float64)
    coords = np.asarray(ARRAY_MIC_COORDS_M, dtype=np.float64)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    expected_us = [round(float(np.dot(coords[i] - coords[j], u) / SPEED_OF_SOUND * 1e6), 1) for i, j in pairs]

    est = ArrayLocalizer360().localize(x, sr)
    err = None
    if est.azimuth_deg is not None:
        err = round(abs((est.azimuth_deg - true_deg + 180.0) % 360.0 - 180.0), 1)

    res = {
        "true_azimuth_deg": true_deg,
        "estimated_azimuth_deg": est.azimuth_deg,
        "circular_error_deg": err,
        "uncertainty_deg": est.uncertainty_deg,
        "confidence": est.confidence,
        "steered_range_m": est.steered_range_m,
        "peak_coherence": est.peak_coherence,
        "fit_agreement": est.fit_agreement,
        "expected_farfield_lags_us": expected_us,
        "measured_lags_us": [p["lag_us"] for p in pair_gcc],
        "triangle_closure_us": closure,
        "packets_decoded": tmeta["packets_decoded"],
        "dropped_packets": tmeta["dropped_packets"],
    }
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Pico COM13 raw audio diagnostics, mic ID & 360 calibration.")
    parser.add_argument("--port", default="COM13", help="Serial COM port (default: COM13)")
    parser.add_argument("--baud", type=int, default=921600, help="Baud rate (default: 921600)")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds (default: 10)")
    parser.add_argument("--out-dir", default="", help="Output directory (defaults to outputs/diagnostics/<ts>)")
    parser.add_argument("--identify-mics", action="store_true", help="Run interactive 4-corner mic ID test")
    parser.add_argument("--calibrate-angle", type=float, default=None, help="Capture & compare against known true angle (0..359)")
    args = parser.parse_args()

    if args.identify_mics:
        run_mic_identification(args.port, args.baud, step_sec=min(args.duration, 4.0))
        return
    if args.calibrate_angle is not None:
        run_direction_calibration(args.port, args.baud, args.calibrate_angle, duration_sec=min(args.duration, 5.0))
        return

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (ROOT / "outputs" / "diagnostics" / ts)
    pcm_all, sr, tmeta = capture_raw_packets(args.port, args.baud, args.duration)
    rep = analyze_and_export(pcm_all, sr, tmeta, out_dir, args.port, args.baud)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

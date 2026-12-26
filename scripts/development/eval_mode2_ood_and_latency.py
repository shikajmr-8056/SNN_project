"""Phase 6 verification: Mode 2 OOD rejection (silence, ESC-50 non-machinery), latency & mic robustness."""

from __future__ import annotations

import csv
import json
import pathlib
import time
import numpy as np
import soundfile as sf

from acoustic_snn.inference.predictor import EventPredictor
from acoustic_snn.preprocessing.pipeline_transform import prepare_audio_window
from acoustic_snn.utils.config import PROJECT_ROOT, REPORTS_DIR, SAMPLE_RATE, TARGET_SAMPLES

UNIFIED_MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "mode2_unified_manifest.csv"
ESC50_CSV = PROJECT_ROOT / "dataset" / "external" / "esc50" / "ESC-50-master" / "meta" / "esc50.csv"
ESC50_AUDIO = PROJECT_ROOT / "dataset" / "external" / "esc50" / "ESC-50-master" / "audio"


def main() -> None:
    pred = EventPredictor()
    print("Loaded machinery dir:", pred.machinery_models_dir)
    print("Loaded baseline dir:", pred.machinery_baseline_dir)
    print("Supported machines:", pred.supported_machine_types)
    print("Statuses:", pred.machinery_statuses)

    results: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machinery_models_dir": str(pred.machinery_models_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "machinery_baseline_dir": str(pred.machinery_baseline_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "machines": {},
    }

    rng = np.random.default_rng(42)
    silent = (rng.standard_normal(TARGET_SAMPLES).astype(np.float32)) * 2.5e-4  # ~-72 dBFS

    ood_clips: list[tuple[str, np.ndarray]] = []
    if ESC50_CSV.is_file() and ESC50_AUDIO.is_dir():
        target_cats = {"crying_baby", "laughing", "clapping", "dog", "rain", "siren", "keyboard_typing", "footsteps"}
        with open(ESC50_CSV, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["category"] in target_cats and len(ood_clips) < 80:
                    p = ESC50_AUDIO / r["filename"]
                    if p.is_file():
                        sig, sr = sf.read(str(p), dtype="float32", always_2d=False)
                        ood_clips.append((r["category"], prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES)))

    for m in ("fan", "pump"):
        if m not in pred.machinery_models:
            continue
        # Warm up
        dummy = (rng.standard_normal(TARGET_SAMPLES).astype(np.float32)) * 0.02
        pred.predict_window(dummy, SAMPLE_RATE, machine_type=m, monitoring_mode="machine")

        # 1. Silence check
        sil_res = pred.predict_window(silent, SAMPLE_RATE, machine_type=m, monitoring_mode="machine")

        # 2. OOD / non-machinery check
        ood_counts: dict[str, int] = {}
        for _, wav in ood_clips:
            o_res = pred.predict_window(wav, SAMPLE_RATE, machine_type=m, monitoring_mode="machine")
            c = o_res.machine_condition or o_res.category or "none"
            ood_counts[c] = ood_counts.get(c, 0) + 1
        n_ood = max(len(ood_clips), 1)
        not_normal_pct = round(100.0 * (n_ood - ood_counts.get("normal", 0)) / n_ood, 2)
        rejected_unknown_pct = round(100.0 * ood_counts.get("unknown", 0) / n_ood, 2)

        # 3. End-to-end inference latency across 30 real clips
        lat_ms = []
        with open(UNIFIED_MANIFEST, newline="", encoding="utf-8") as fh:
            sample_rows = [
                r for r in csv.DictReader(fh)
                if r["machine_type"] == m and r["dcase_split"] == "test"
            ][:30]
        for r in sample_rows:
            sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"]), dtype="float32", always_2d=False)
            t0 = time.perf_counter()
            pred.predict_window(sig, int(sr), machine_type=m, monitoring_mode="machine")
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        results["machines"][m] = {
            "silence_check": {
                "category": sil_res.category,
                "machine_condition": sil_res.machine_condition,
                "rms_db": round(sil_res.rms_db, 2),
            },
            "ood_non_machinery_esc50": {
                "n_clips": len(ood_clips),
                "condition_counts": ood_counts,
                "rejected_as_unknown_pct": rejected_unknown_pct,
                "not_classified_as_normal_pct": not_normal_pct,
            },
            "end_to_end_latency_ms": {
                "mean": round(float(np.mean(lat_ms)), 2) if lat_ms else None,
                "p95": round(float(np.percentile(lat_ms, 95)), 2) if lat_ms else None,
                "max": round(float(np.max(lat_ms)), 2) if lat_ms else None,
            },
        }
        print(
            f"[{m}] silence={sil_res.category}/{sil_res.machine_condition} | "
            f"OOD({len(ood_clips)})={ood_counts} (unknown={rejected_unknown_pct}%, not_normal={not_normal_pct}%) | "
            f"e2e_lat mean={results['machines'][m]['end_to_end_latency_ms']['mean']}ms "
            f"p95={results['machines'][m]['end_to_end_latency_ms']['p95']}ms"
        )

    out_path = REPORTS_DIR / "mode2_ood_and_latency.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved OOD & latency report to {out_path}")


if __name__ == "__main__":
    main()

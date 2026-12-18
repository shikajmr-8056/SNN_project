"""Phase 5 evaluation & baseline calibration for Mode 2 Industrial Machinery (Fan & Pump)."""

import argparse
from collections import defaultdict
import csv
import json
import pathlib
import random
import time
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import soundfile as sf
import torch

from acoustic_snn.inference.machinery_baseline import (
    MachineryBaselineProfile,
    extract_machinery_batch,
    extract_machinery_features_and_prob,
    fit_normal_baseline,
)
from acoustic_snn.networks.spiking_cnn import SpikingConvClassifier
from acoustic_snn.preprocessing.pipeline_transform import NormalizationStats, prepare_audio_window
from acoustic_snn.utils.config import (
    MACHINERY_BASELINE_DIR,
    MACHINERY_MANIFEST_PATH,
    MACHINERY_SNN_MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_RATE,
    TARGET_SAMPLES,
)


def _load_machinery_snn(machine_type: str) -> tuple[SpikingConvClassifier, NormalizationStats, dict]:
    mdir = MACHINERY_SNN_MODELS_DIR / machine_type
    meta = json.loads((mdir / "metadata.json").read_text(encoding="utf-8"))
    mc = meta["model_config"]
    stats = NormalizationStats.from_dict(meta["normalization"])
    net = SpikingConvClassifier(
        in_channels=int(mc["in_channels"]),
        hidden_channels=int(mc["hidden_channels"]),
        output_size=int(mc["output_size"]),
        beta=float(mc.get("beta", 0.85)),
    )
    net.load_state_dict(torch.load(mdir / "weights.pt", map_location="cpu", weights_only=True))
    net.eval()
    return net, stats, meta


def _load_clips(rows: list[dict]) -> tuple[list[np.ndarray], np.ndarray]:
    clips, ys = [], []
    for r in rows:
        sig, sr = sf.read(str(PROJECT_ROOT / r["clip_relpath"].strip()), dtype="float32", always_2d=False)
        clips.append(prepare_audio_window(sig, int(sr), SAMPLE_RATE, TARGET_SAMPLES))
        ys.append(1 if r["condition"].strip() == "abnormal" else 0)
    return clips, np.asarray(ys, dtype=np.int64)


def _eval_baseline_metrics(
    profile: MachineryBaselineProfile,
    net: SpikingConvClassifier,
    stats: NormalizationStats,
    rate_scale: float,
    clips: list[np.ndarray],
    y_true: np.ndarray,
) -> dict:
    scores = []
    snn_scores = []
    preds = []
    conds = []
    lats, specs, p_abns, rms_vals = extract_machinery_batch(net, stats, clips, rate_scale=rate_scale)
    for lat, spec, p_abn, rms_db in zip(lats, specs, p_abns, rms_vals):
        res = profile.score_window(lat, spec, float(p_abn), float(rms_db), uncertain_half_band=0.0)
        scores.append(res.anomaly_score)
        snn_scores.append(float(p_abn))
        preds.append(1 if res.condition == "abnormal" else 0)
        conds.append(res.condition)

    sc_arr = np.asarray(scores, dtype=np.float64)
    y_pred = np.asarray(preds, dtype=np.int64)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    auc = float(roc_auc_score(y_true, sc_arr)) if len(np.unique(y_true)) == 2 else 0.0
    pauc = float(roc_auc_score(y_true, sc_arr, max_fpr=0.1)) if len(np.unique(y_true)) == 2 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Supervised SNN pAUC for direct comparison
    snn_arr = np.asarray(snn_scores, dtype=np.float64)
    snn_auc = float(roc_auc_score(y_true, snn_arr)) if len(np.unique(y_true)) == 2 else 0.0
    snn_pauc = float(roc_auc_score(y_true, snn_arr, max_fpr=0.1)) if len(np.unique(y_true)) == 2 else 0.0

    return {
        "n_clips": len(y_true),
        "n_normal": int((y_true == 0).sum()),
        "n_abnormal": int((y_true == 1).sum()),
        "roc_auc": round(auc, 4),
        "pauc_max_fpr_0_1": round(pauc, 4),
        "f1_score": round(f1, 4),
        "false_alarm_rate_normal": round(fp / max(fp + tn, 1), 4),
        "miss_rate_abnormal": round(fn / max(fn + tp, 1), 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "supervised_snn_roc_auc": round(snn_auc, 4),
        "supervised_snn_pauc_0_1": round(snn_pauc, 4),
    }


def evaluate_and_build_mode2_baselines(
    machines: tuple[str, ...] = ("fan", "pump"),
    manifest_path: pathlib.Path = MACHINERY_MANIFEST_PATH,
    baseline_root: pathlib.Path = MACHINERY_BASELINE_DIR,
    seed: int = RANDOM_SEED,
) -> dict:
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machines": {}}

    with open(manifest_path, newline="", encoding="utf-8") as fh:
        all_manifest = [r for r in csv.DictReader(fh) if r.get("status") == "saved" and r.get("split") in ("val", "test")]

    for m in machines:
        net, stats, meta = _load_machinery_snn(m)
        rate_scale = float((meta.get("decision_thresholds") or {}).get("rate_logit_scale", 4.0))
        m_rows = [r for r in all_manifest if r.get("machine_type") == m]

        # Reproduce exact recording-held-out split from train_mode2_snn.py
        by_src = defaultdict(list)
        for r in m_rows:
            by_src[r["source_file"]].append(r)

        rng = random.Random(seed)
        tr_sess, va_sess, te_sess = [], [], []
        for mid in sorted({r["machine_id"] for r in m_rows}):
            for cond in ("normal", "abnormal"):
                srcs = sorted([s for s, rs in by_src.items() if rs[0]["machine_id"] == mid and rs[0]["condition"] == cond])
                rng.shuffle(srcs)
                n = len(srcs)
                nv = max(2, int(round(0.15 * n)))
                nt = max(2, int(round(0.15 * n)))
                for s in srcs[:nv]:
                    va_sess.extend(by_src[s])
                for s in srcs[nv : nv + nt]:
                    te_sess.extend(by_src[s])
                for s in srcs[nv + nt :]:
                    tr_sess.extend(by_src[s])

        tr_norm_rows = [r for r in tr_sess if r["condition"] == "normal"]
        tr_norm_clips, _ = _load_clips(tr_norm_rows)
        te_clips, te_y = _load_clips(te_sess)

        # Fit and save default DCASE normal baseline combining SNN latent + spectral profile
        default_profile = fit_normal_baseline(
            machine_type=m,
            net=net,
            stats=stats,
            normal_clips=tr_norm_clips,
            rate_scale=rate_scale,
            k_sigma=2.4,
            supervised_blend=0.55,
            machine_label=f"{m} (DCASE multi-unit baseline)",
        )
        saved_path = default_profile.save(baseline_root)
        sess_metrics = _eval_baseline_metrics(default_profile, net, stats, rate_scale, te_clips, te_y)

        # Test inactive detection on quiet silence clip (-72 dBFS)
        silent = (np.random.default_rng(seed).standard_normal(TARGET_SAMPLES).astype(np.float32)) * 2.5e-4
        lat_s, spec_s, pabn_s, rms_s = extract_machinery_features_and_prob(net, stats, silent, rate_scale=rate_scale)
        inact_res = default_profile.score_window(lat_s, spec_s, pabn_s, rms_s)

        # Unseen physical unit id_06: compare zero-shot vs normal-baseline calibration (15 & 30 normal clips)
        id06_norm_rows = [r for r in m_rows if r["machine_id"] == "id_06" and r["condition"] == "normal"]
        id06_abn_rows = [r for r in m_rows if r["machine_id"] == "id_06" and r["condition"] == "abnormal"]
        # Deterministic recording shuffle for fair id_06 calibration vs held-out normal test split
        id06_srcs = sorted({r["source_file"] for r in id06_norm_rows})
        rng06 = random.Random(seed + 7)
        rng06.shuffle(id06_srcs)
        by_src06 = {s: [r for r in id06_norm_rows if r["source_file"] == s] for s in id06_srcs}

        # Hold out last 40% of id_06 normal clips + ALL abnormal id_06 clips strictly for testing!
        n_hold = max(10, int(round(0.40 * len(id06_srcs))))
        id06_cal_pool = [r for s in id06_srcs[:-n_hold] for r in by_src06[s]]
        id06_test_norm = [r for s in id06_srcs[-n_hold:] for r in by_src06[s]]
        id06_eval_rows = id06_test_norm + id06_abn_rows
        id06_eval_clips, id06_eval_y = _load_clips(id06_eval_rows)

        zero_shot_id06 = _eval_baseline_metrics(default_profile, net, stats, rate_scale, id06_eval_clips, id06_eval_y)

        cal_15_clips, _ = _load_clips(id06_cal_pool[:15])
        prof_15 = fit_normal_baseline(
            machine_type=m,
            net=net,
            stats=stats,
            normal_clips=cal_15_clips,
            rate_scale=rate_scale,
            k_sigma=2.3,
            supervised_blend=0.20,
            machine_label=f"{m} id_06 (15-clip normal calibration)",
        )
        cal15_id06 = _eval_baseline_metrics(prof_15, net, stats, rate_scale, id06_eval_clips, id06_eval_y)

        cal_all_clips, _ = _load_clips(id06_cal_pool[:30])
        prof_30 = fit_normal_baseline(
            machine_type=m,
            net=net,
            stats=stats,
            normal_clips=cal_all_clips,
            rate_scale=rate_scale,
            k_sigma=2.3,
            supervised_blend=0.20,
            machine_label=f"{m} id_06 (30-clip normal calibration)",
        )
        cal30_id06 = _eval_baseline_metrics(prof_30, net, stats, rate_scale, id06_eval_clips, id06_eval_y)

        report["machines"][m] = {
            "baseline_path": str(saved_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "session_held_out": sess_metrics,
            "inactive_gate_check": {"rms_db": inact_res.rms_db, "condition": inact_res.condition},
            "unseen_unit_id06": {
                "eval_clips": len(id06_eval_y),
                "zero_shot_default_baseline": zero_shot_id06,
                "unit_calibrated_15_normal": cal15_id06,
                "unit_calibrated_30_normal": cal30_id06,
            },
        }
        print(
            f"[Mode 2 {m}] sess AUC={sess_metrics['roc_auc']:.4f} pAUC={sess_metrics['pauc_max_fpr_0_1']:.4f} "
            f"FAR={sess_metrics['false_alarm_rate_normal']*100:.1f}% | "
            f"unseen id_06 zero-shot AUC={zero_shot_id06['roc_auc']:.4f} FAR={zero_shot_id06['false_alarm_rate_normal']*100:.1f}% -> "
            f"15-clip calibrated AUC={cal15_id06['roc_auc']:.4f} FAR={cal15_id06['false_alarm_rate_normal']*100:.1f}%",
            flush=True,
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "mode2_anomaly_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate Mode 2 SNN latent + normal baseline anomaly scoring.")
    p.add_argument("--machines", nargs="+", default=["fan", "pump"])
    args = p.parse_args()
    evaluate_and_build_mode2_baselines(machines=tuple(args.machines))

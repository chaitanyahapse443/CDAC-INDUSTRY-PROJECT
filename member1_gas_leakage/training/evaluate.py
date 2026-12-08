"""Evaluate Member 1 models and hybrid detection service on held-out test episodes."""

import json
import math
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support

from app.config import Settings, get_settings
from app.detection.ml_inference import LeakageMLPredictor
from app.detection.service import LeakageDetectionService
from app.main import create_app
from app.preprocessing.features import FEATURE_NAMES
from app.schemas.common import DataSourceType, LeakClass, VentilationLevel
from app.schemas.telemetry import SensorMetadata, TelemetryAnalysisRequest, TelemetryReading

PUBLIC_CLASSES: list[str] = [
    LeakClass.NO_LEAK.value,
    LeakClass.SLOW_LEAK.value,
    LeakClass.MODERATE_LEAK.value,
    LeakClass.CRITICAL_LEAK.value,
]


def _map_target_to_public(target: str) -> str:
    if target in ("AMBIENT_SPIKE", "NORMAL"):
        return LeakClass.NO_LEAK.value
    return target


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> dict[str, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return {"rate": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0, "n": 0}
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "rate": round(float(p), 4),
        "ci_95_low": round(float(max(0.0, center - margin)), 4),
        "ci_95_high": round(float(min(1.0, center + margin)), 4),
        "n": int(total),
    }


def evaluate_member1(settings: Settings) -> dict[str, Any]:
    """Run held-out episode evaluation, time-to-detection, and API latency benchmarks."""
    artifacts_dir = settings.resolved_artifacts_dir
    feat_path = artifacts_dir / "feature_windows_dataset.csv"
    raw_path = artifacts_dir / "synthetic_telemetry_episodes.csv"

    if not feat_path.exists() or not raw_path.exists():
        raise FileNotFoundError("Dataset CSVs not found. Run training/generate_dataset.py first.")

    predictor = LeakageMLPredictor(
        bundle_path=settings.model_bundle_path,
        metadata_path=settings.model_metadata_path,
    )
    if not predictor.models_loaded:
        raise RuntimeError("Trained model bundle not loaded. Run training/train_models.py first.")

    feat_df = pd.read_csv(feat_path)
    raw_df = pd.read_csv(raw_path)

    test_feat = feat_df[feat_df["split"] == "test"].copy()
    test_raw = raw_df[raw_df["split"] == "test"].copy()

    if test_feat.empty or test_raw.empty:
        raise ValueError("Held-out test split is empty.")

    # 1. Window-level ML classification evaluation (mapping AMBIENT_SPIKE -> NO_LEAK)
    x_test = test_feat[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_true_raw = test_feat["target_class"].to_numpy()
    y_true_public = np.array([_map_target_to_public(lbl) for lbl in y_true_raw])

    ml_preds: list[str] = []
    spike_false_alarms_ml = 0
    spike_total = 0

    for idx, row_vec in enumerate(x_test):
        pred = predictor.predict(row_vec)
        assert pred is not None
        ml_preds.append(pred.predicted_leak_class.value)
        if y_true_raw[idx] == "AMBIENT_SPIKE":
            spike_total += 1
            if pred.predicted_leak_class != LeakClass.NO_LEAK:
                spike_false_alarms_ml += 1

    y_pred_arr = np.array(ml_preds)
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true_public,
        y_pred_arr,
        labels=PUBLIC_CLASSES,
        zero_division=0,
    )
    macro_f1 = float(
        f1_score(y_true_public, y_pred_arr, labels=PUBLIC_CLASSES, average="macro", zero_division=0)
    )

    per_class_metrics: dict[str, dict[str, float | int]] = {}
    for i, cls_name in enumerate(PUBLIC_CLASSES):
        per_class_metrics[cls_name] = {
            "precision": round(float(precisions[i]), 4),
            "recall": round(float(recalls[i]), 4),
            "f1_score": round(float(f1s[i]), 4),
            "support": int(supports[i]),
        }

    # 2. Full Hybrid Service Evaluation on Held-Out Episodes (TTD + Spike FAR + Hybrid Metrics)
    service = LeakageDetectionService(settings=settings, predictor=predictor)
    max_window_samples = max(
        settings.min_samples_for_analysis,
        int(settings.medium_window_sec // 5.0) + 1,
    )

    ttd_by_scenario: dict[str, list[float]] = {
        "SLOW_LEAK": [],
        "MODERATE_LEAK": [],
        "CRITICAL_BURST_LEAK": [],
        "INTERMITTENT_LEAK": [],
    }
    missed_leak_episodes: dict[str, int] = dict.fromkeys(ttd_by_scenario, 0)
    hybrid_spike_false_alarms = 0
    hybrid_spike_episodes = 0
    normal_false_alarms = 0
    normal_episodes = 0

    hybrid_y_true: list[str] = []
    hybrid_y_pred: list[str] = []
    hybrid_spike_win_total = 0
    hybrid_spike_win_fa = 0

    for episode_id, ep_df in test_raw.groupby("episode_id", sort=False):
        ep_df = ep_df.sort_values("step_index")
        scenario = str(ep_df["ground_truth_scenario"].iloc[0])
        vent = VentilationLevel(str(ep_df["ventilation_level"].iloc[0]))

        # Find onset elapsed_sec from ground_truth_state
        leak_labels = ["SLOW_LEAK", "MODERATE_LEAK", "CRITICAL_LEAK"]
        leak_rows = ep_df[ep_df["ground_truth_state"].isin(leak_labels)]
        onset_sec = float(leak_rows["elapsed_sec"].iloc[0]) if not leak_rows.empty else None

        readings_list = [
            TelemetryReading(
                timestamp=pd.Timestamp(r["timestamp"]).to_pydatetime(),
                lpg_ppm=None if pd.isna(r["lpg_ppm"]) else float(r["lpg_ppm"]),
                temperature_c=float(r["temperature_c"]),
                humidity_pct=float(r["humidity_pct"]),
            )
            for _, r in ep_df.iterrows()
        ]
        elapsed_arr = ep_df["elapsed_sec"].to_numpy(dtype=float)
        gt_states = ep_df["ground_truth_state"].astype(str).tolist()

        ep_flagged_leak = False
        first_detect_sec: float | None = None

        for end_i in range(settings.min_samples_for_analysis, len(readings_list) + 1):
            start_i = max(0, end_i - max_window_samples)
            req = TelemetryAnalysisRequest(
                request_id=f"eval-{episode_id}-{end_i}",
                cylinder_id="EVAL-CYL",
                location_id="EVAL-LAB",
                data_source_type=DataSourceType.SIMULATED,
                sensor_metadata=SensorMetadata(
                    sensor_id="SIM-EVAL-01",
                    sensor_model="MQ-6_EQUIVALENT",
                    sampling_interval_sec=5.0,
                    ventilation_level=vent,
                    calibrated=False,
                ),
                readings=readings_list[start_i:end_i],
            )
            resp = service.analyze(req)
            cur_t = float(elapsed_arr[end_i - 1])
            gt_raw = gt_states[end_i - 1]
            hybrid_y_true.append(_map_target_to_public(gt_raw))
            hybrid_y_pred.append(resp.assessment.leak_class.value)

            if gt_raw == "AMBIENT_SPIKE":
                hybrid_spike_win_total += 1
                if resp.assessment.leak_detected:
                    hybrid_spike_win_fa += 1

            if resp.assessment.leak_detected:
                ep_flagged_leak = True
                if onset_sec is not None and cur_t >= onset_sec and first_detect_sec is None:
                    first_detect_sec = cur_t - onset_sec

        if scenario == "AMBIENT_SPIKE":
            hybrid_spike_episodes += 1
            if ep_flagged_leak:
                hybrid_spike_false_alarms += 1
        elif scenario == "NORMAL":
            normal_episodes += 1
            if ep_flagged_leak:
                normal_false_alarms += 1
        elif scenario in ttd_by_scenario and onset_sec is not None:
            if first_detect_sec is not None:
                ttd_by_scenario[scenario].append(first_detect_sec)
            else:
                missed_leak_episodes[scenario] += 1

    # Compute full hybrid window-level metrics + 95% Wilson CIs
    hyb_true_arr = np.array(hybrid_y_true)
    hyb_pred_arr = np.array(hybrid_y_pred)
    h_prec, h_rec, h_f1, h_sup = precision_recall_fscore_support(
        hyb_true_arr,
        hyb_pred_arr,
        labels=PUBLIC_CLASSES,
        zero_division=0,
    )
    hybrid_macro_f1 = float(
        f1_score(
            hyb_true_arr, hyb_pred_arr, labels=PUBLIC_CLASSES, average="macro", zero_division=0
        )
    )
    hybrid_per_class: dict[str, dict[str, float | int]] = {}
    for i, cls_name in enumerate(PUBLIC_CLASSES):
        hybrid_per_class[cls_name] = {
            "precision": round(float(h_prec[i]), 4),
            "recall": round(float(h_rec[i]), 4),
            "f1_score": round(float(h_f1[i]), 4),
            "support": int(h_sup[i]),
        }

    slow_mask = hyb_true_arr == LeakClass.SLOW_LEAK.value
    crit_mask = hyb_true_arr == LeakClass.CRITICAL_LEAK.value
    slow_tp = int(np.sum(hyb_pred_arr[slow_mask] == LeakClass.SLOW_LEAK.value))
    crit_tp = int(np.sum(hyb_pred_arr[crit_mask] == LeakClass.CRITICAL_LEAK.value))

    ttd_summary: dict[str, dict[str, float | int | None]] = {}
    for scen, values in ttd_by_scenario.items():
        ttd_summary[scen] = {
            "detected_episodes": len(values),
            "missed_episodes": missed_leak_episodes[scen],
            "mean_ttd_sec": round(float(np.mean(values)), 2) if values else None,
            "median_ttd_sec": round(float(np.median(values)), 2) if values else None,
            "max_ttd_sec": round(float(np.max(values)), 2) if values else None,
        }

    # 3. API Inference Latency Benchmark via FastAPI TestClient
    app = create_app(settings=settings)
    sample_payload = {
        "request_id": "latency-bench",
        "cylinder_id": "CYL-BENCH",
        "location_id": "BENCH",
        "data_source_type": "SIMULATED",
        "sensor_metadata": {
            "sensor_id": "SIM-MQ6-01",
            "sensor_model": "MQ-6_EQUIVALENT",
            "sampling_interval_sec": 5.0,
            "ventilation_level": "MEDIUM",
            "calibrated": False,
        },
        "readings": [
            {
                "timestamp": r["timestamp"],
                "lpg_ppm": float(r["lpg_ppm"]),
                "temperature_c": float(r["temperature_c"]),
                "humidity_pct": float(r["humidity_pct"]),
            }
            for _, r in test_raw.head(36).iterrows()
        ],
    }

    latencies_ms: list[float] = []
    with TestClient(app) as client:
        # Warmup request
        client.post("/api/v1/leakage/analyze", json=sample_payload)
        for _ in range(30):
            t0 = time.perf_counter()
            r = client.post("/api/v1/leakage/analyze", json=sample_payload)
            assert r.status_code == 200
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    ml_slow_mask = y_true_public == LeakClass.SLOW_LEAK.value
    ml_crit_mask = y_true_public == LeakClass.CRITICAL_LEAK.value
    ml_slow_tp = int(np.sum(y_pred_arr[ml_slow_mask] == LeakClass.SLOW_LEAK.value))
    ml_crit_tp = int(np.sum(y_pred_arr[ml_crit_mask] == LeakClass.CRITICAL_LEAK.value))

    report: dict[str, Any] = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "model_version": predictor.model_version,
        "evaluation_scope": "held_out_synthetic_test_episodes",
        "test_window_count": int(len(test_feat)),
        "test_hybrid_evaluated_window_count": int(len(hybrid_y_true)),
        "test_episode_count": int(test_raw["episode_id"].nunique()),
        "window_level_ml_metrics": {
            "per_class": per_class_metrics,
            "macro_f1": round(macro_f1, 4),
            "slow_leak_recall": per_class_metrics[LeakClass.SLOW_LEAK.value]["recall"],
            "slow_leak_recall_ci_95": _wilson_ci(ml_slow_tp, int(np.sum(ml_slow_mask))),
            "critical_leak_recall": per_class_metrics[LeakClass.CRITICAL_LEAK.value]["recall"],
            "critical_leak_recall_ci_95": _wilson_ci(ml_crit_tp, int(np.sum(ml_crit_mask))),
            "ambient_spike_window_false_alarm_rate": round(
                spike_false_alarms_ml / max(spike_total, 1), 4
            ),
            "ambient_spike_window_false_alarm_ci_95": _wilson_ci(
                spike_false_alarms_ml, spike_total
            ),
            "ambient_spike_window_count": spike_total,
            "classification_report_text": classification_report(
                y_true_public, y_pred_arr, labels=PUBLIC_CLASSES, zero_division=0
            ),
        },
        "window_level_hybrid_metrics": {
            "per_class": hybrid_per_class,
            "macro_f1": round(hybrid_macro_f1, 4),
            "slow_leak_recall": hybrid_per_class[LeakClass.SLOW_LEAK.value]["recall"],
            "slow_leak_recall_ci_95": _wilson_ci(slow_tp, int(np.sum(slow_mask))),
            "critical_leak_recall": hybrid_per_class[LeakClass.CRITICAL_LEAK.value]["recall"],
            "critical_leak_recall_ci_95": _wilson_ci(crit_tp, int(np.sum(crit_mask))),
            "ambient_spike_window_false_alarm_rate": round(
                hybrid_spike_win_fa / max(hybrid_spike_win_total, 1), 4
            ),
            "ambient_spike_window_false_alarm_ci_95": _wilson_ci(
                hybrid_spike_win_fa, hybrid_spike_win_total
            ),
            "ambient_spike_window_count": hybrid_spike_win_total,
            "classification_report_text": classification_report(
                hyb_true_arr, hyb_pred_arr, labels=PUBLIC_CLASSES, zero_division=0
            ),
        },
        "episode_level_hybrid_metrics": {
            "time_to_detection_sec": ttd_summary,
            "ambient_spike_episode_false_alarm_rate": round(
                hybrid_spike_false_alarms / max(hybrid_spike_episodes, 1), 4
            ),
            "ambient_spike_episode_false_alarm_ci_95": _wilson_ci(
                hybrid_spike_false_alarms, hybrid_spike_episodes
            ),
            "ambient_spike_episodes_tested": hybrid_spike_episodes,
            "normal_episode_false_alarm_rate": round(
                normal_false_alarms / max(normal_episodes, 1), 4
            ),
            "normal_episode_false_alarm_ci_95": _wilson_ci(
                normal_false_alarms, normal_episodes
            ),
            "normal_episodes_tested": normal_episodes,
        },
        "api_inference_latency_ms": {
            "iterations": len(latencies_ms),
            "mean_ms": round(float(np.mean(latencies_ms)), 2),
            "p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        },
        "limitations": [
            (
                "All training and evaluation episodes are generated from a first-order "
                "software box model, not real physical LPG sensor hardware."
            ),
            (
                "Simulated MQ-6 equivalent responses do not capture real-world "
                "cross-sensitivity (e.g., ethanol/cooking vapors beyond modeled transient "
                "spikes), sensor aging, or enclosure turbulence."
            ),
            (
                "Threshold defaults and normalized risk_score (0-100) must be recalibrated "
                "with physical sensor measurements before real safety deployment."
            ),
        ],
    }

    report_path = artifacts_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    settings = get_settings()
    report = evaluate_member1(settings=settings)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

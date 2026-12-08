# Integration Guide for Members 3 & 4

This document defines how **Member 4 (Application & Cloud Integration)** and **Member 3 (Gas Estimation & Predictive Maintenance)** consume Member 1's REST API without accessing internal Python code.

---

## 1. Service Base URL & Discovery

- **Default Local Base URL:** `http://localhost:8001`
- **Versioned API Prefix:** `/api/v1`
- **Interactive Swagger Docs:** `http://localhost:8001/docs`
- **Machine-Readable Schema:** `http://localhost:8001/openapi.json`

---

## 2. Available Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service readiness, `models_loaded`, `model_version`, and calibration notice. |
| `POST` | `/api/v1/leakage/analyze` | Core inference endpoint for simulated or hardware gas telemetry windows. |
| `POST` | `/api/v1/leakage/simulate/generate` | Generates a complete synthetic scenario episode with ground-truth labels. |
| `POST` | `/api/v1/leakage/simulate/sessions` | Creates a stateful simulation session for live dashboard playback. |
| `GET` | `/api/v1/leakage/simulate/sessions/{session_id}` | Retrieves current simulation session buffer and latest assessment. |
| `DELETE` | `/api/v1/leakage/simulate/sessions/{session_id}` | Terminates a simulation session. |
| `POST` | `/api/v1/leakage/simulate/step` | Advances a session by `N` steps and returns new readings + updated assessment. |

---

## 3. Member 4 Orchestration Flow

### A. Live Dashboard Simulation Playback
1. Call `POST /api/v1/leakage/simulate/sessions` with the user's selected scenario (`NORMAL`, `AMBIENT_SPIKE`, `SLOW_LEAK`, `MODERATE_LEAK`, `CRITICAL_BURST_LEAK`, `INTERMITTENT_LEAK`, `SENSOR_FAULT`) and `ventilation_level` (`LOW`, `MEDIUM`, `HIGH`).
2. Poll `POST /api/v1/leakage/simulate/step` every few seconds with `{"session_id": "...", "steps": 1, "run_analysis": true}`.
3. Render `new_readings` on the telemetry chart and display a **`[SIMULATED]`** badge whenever `data_source_type == "SIMULATED"`.
4. Store `analysis` in Firebase/Cloud DB and trigger alerts based on `analysis.assessment.risk_level`:
   - `LOW` → Normal status (`NORMAL_MONITORING`).
   - `MODERATE` → In-app warning (`INSPECT_VALVE_AND_VENTILATE`, `COLLECT_MORE_SAMPLES_AND_VERIFY_SENSOR`, or `CALIBRATE_HARDWARE_SENSOR`).
   - `HIGH` → Push/Email warning (`SHUT_OFF_VALVE_AND_VENTILATE` or `CHECK_SENSOR_HARDWARE`).
   - `CRITICAL` → Emergency alert (`EVACUATE_AND_EMERGENCY_SHUTOFF`).

### B. Future Physical Hardware Bridge
When an IoT gateway (e.g., ESP32 + MQ-6) sends real readings:
- Post to `POST /api/v1/leakage/analyze` with `"data_source_type": "HARDWARE"`.
- Populate `sensor_metadata.device_id` / `sensor_id`, `sensor_model`, and `calibrated` (`true` or `false`).
- Note: If `calibrated` is `false`, Member 1 flags `UNCALIBRATED_HARDWARE_SENSOR` and marks `sensor_health_status = "DEGRADED"` so uncalibrated hardware is never treated as certified safe.

---

## 4. Member 3 Consumption (Cylinder Health Index Fusion)

Member 4 passes the following fields from Member 1's `TelemetryAnalysisResponse` into Member 3's health-index endpoint:
- `data_source_type`: `"SIMULATED"` or `"HARDWARE"`
- `assessment.leak_detected`: `bool`
- `assessment.leak_class`: `"NO_LEAK" | "SLOW_LEAK" | "MODERATE_LEAK" | "CRITICAL_LEAK" | "SENSOR_FAULT"`
- `assessment.risk_level`: `"LOW" | "MODERATE" | "HIGH" | "CRITICAL"`
- `assessment.risk_score`: `float` (`0.0` to `100.0`, normalized score for CHI weighting)
- `assessment.confidence`: `float` (`0.0` to `1.0`)
- `assessment.sensor_health_status`: `"OK" | "DEGRADED" | "FAULTY" | "INSUFFICIENT_DATA"`

> **CHI Guidance for Member 3:** If `sensor_health_status == "FAULTY"` or `leak_class == "SENSOR_FAULT"`, treat gas telemetry reliability as compromised and reflect a sensor-maintenance warning in the CHI recommendations rather than assuming zero leakage.

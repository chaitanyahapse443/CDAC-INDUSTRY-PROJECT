"""API integration & contract tests for Member 1 FastAPI endpoints."""

from fastapi.testclient import TestClient


def test_health_and_swagger_docs(api_client: TestClient) -> None:
    """Health endpoint and OpenAPI / Swagger UI must respond 200."""
    health = api_client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "models_loaded" in body
    assert "calibration_notice" in body

    docs = api_client.get("/docs")
    assert docs.status_code == 200

    openapi = api_client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/api/v1/leakage/analyze" in openapi.json()["paths"]


def test_malformed_requests_return_422(api_client: TestClient) -> None:
    """Empty readings and naive timestamps must be rejected with HTTP 422."""
    # Empty readings
    r1 = api_client.post(
        "/api/v1/leakage/analyze",
        json={
            "request_id": "bad-1",
            "cylinder_id": "CYL-001",
            "data_source_type": "SIMULATED",
            "sensor_metadata": {"sensor_id": "S1"},
            "readings": [],
        },
    )
    assert r1.status_code == 422

    # Naive timestamp without timezone
    r2 = api_client.post(
        "/api/v1/leakage/analyze",
        json={
            "request_id": "bad-2",
            "cylinder_id": "CYL-001",
            "data_source_type": "SIMULATED",
            "sensor_metadata": {"sensor_id": "S1"},
            "readings": [{"timestamp": "2026-12-08T05:30:00", "lpg_ppm": 25.0}],
        },
    )
    assert r2.status_code == 422


def test_simulate_generate_then_analyze_contract(api_client: TestClient) -> None:
    """Generated simulation readings can be fed into /analyze while preserving contract."""
    sim_resp = api_client.post(
        "/api/v1/leakage/simulate/generate",
        json={
            "cylinder_id": "CYL-100",
            "scenario": "CRITICAL_BURST_LEAK",
            "duration_sec": 120,
            "sampling_interval_sec": 5.0,
            "ventilation_level": "LOW",
            "leak_onset_sec": 20,
            "random_seed": 7,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["data_source_type"] == "SIMULATED"
    assert len(sim_data["readings"]) > 10

    analyze_resp = api_client.post(
        "/api/v1/leakage/analyze",
        json={
            "request_id": "req-sim-100",
            "cylinder_id": "CYL-100",
            "location_id": "KITCHEN-MAIN",
            "data_source_type": "SIMULATED",
            "sensor_metadata": {
                "sensor_id": "SIM-MQ6-01",
                "sensor_model": "MQ-6_EQUIVALENT",
                "sampling_interval_sec": 5.0,
                "ventilation_level": "LOW",
                "calibrated": False,
            },
            # Passing raw simulation reading objects directly verifies ground_truth is ignored
            "readings": sim_data["readings"][-20:],
        },
    )
    assert analyze_resp.status_code == 200
    data = analyze_resp.json()

    # Exact top-level contract keys
    assert set(data.keys()) == {
        "request_id",
        "cylinder_id",
        "assessed_at",
        "data_source_type",
        "model_version",
        "assessment",
        "telemetry_summary",
        "diagnostics",
    }
    assert set(data["assessment"].keys()) == {
        "leak_detected",
        "leak_class",
        "risk_level",
        "risk_score",
        "confidence",
        "recommended_action",
        "sensor_health_status",
    }
    assert set(data["telemetry_summary"].keys()) == {
        "window_start",
        "window_end",
        "sample_count",
        "latest_lpg_ppm",
        "max_lpg_ppm",
        "mean_lpg_ppm",
        "rate_of_change_ppm_per_sec",
    }
    assert {
        "detection_source",
        "triggered_rules",
        "ml_class_probabilities",
        "anomaly_score",
        "transient_spike_detected",
        "reasons",
    }.issubset(data["diagnostics"].keys())

    assert data["data_source_type"] == "SIMULATED"
    assert data["assessment"]["leak_detected"] is True
    assert data["assessment"]["risk_level"] == "CRITICAL"
    assert 0.0 <= data["assessment"]["risk_score"] <= 100.0


def test_hardware_provenance_and_fault_handling(api_client: TestClient) -> None:
    """HARDWARE provenance is preserved and faulty hardware readings return SENSOR_FAULT."""
    resp = api_client.post(
        "/api/v1/leakage/analyze",
        json={
            "request_id": "hw-req-1",
            "cylinder_id": "CYL-HW-1",
            "location_id": "STORAGE-BAY",
            "data_source_type": "HARDWARE",
            "sensor_metadata": {
                "sensor_id": "ESP32-NODE-09",
                "sensor_model": "MQ-6",
                "sampling_interval_sec": 5.0,
                "ventilation_level": "MEDIUM",
                "calibrated": True,
            },
            "readings": [
                {"timestamp": "2026-12-08T05:30:00Z", "lpg_ppm": None},
                {"timestamp": "2026-12-08T05:30:05Z", "lpg_ppm": -5.0},
                {"timestamp": "2026-12-08T05:30:10Z", "lpg_ppm": None},
                {"timestamp": "2026-12-08T05:30:15Z", "lpg_ppm": None},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["data_source_type"] == "HARDWARE"
    assert body["assessment"]["leak_class"] == "SENSOR_FAULT"
    assert body["assessment"]["sensor_health_status"] == "FAULTY"
    assert body["assessment"]["risk_level"] in ("HIGH", "CRITICAL")


def test_simulation_session_lifecycle_and_step(api_client: TestClient) -> None:
    """Create, step, inspect, and delete an incremental simulation session."""
    create_resp = api_client.post(
        "/api/v1/leakage/simulate/sessions",
        json={
            "cylinder_id": "CYL-STREAM-1",
            "scenario": "SLOW_LEAK",
            "sampling_interval_sec": 5.0,
            "ventilation_level": "LOW",
            "leak_onset_sec": 15,
            "random_seed": 42,
        },
    )
    assert create_resp.status_code == 201
    session_id = create_resp.json()["session_id"]

    step_resp = api_client.post(
        "/api/v1/leakage/simulate/step",
        json={"session_id": session_id, "steps": 6, "run_analysis": True},
    )
    assert step_resp.status_code == 200
    step_data = step_resp.json()
    assert step_data["step_index"] == 6
    assert len(step_data["new_readings"]) == 6
    assert step_data["analysis"] is not None
    assert step_data["analysis"]["data_source_type"] == "SIMULATED"

    get_resp = api_client.get(f"/api/v1/leakage/simulate/sessions/{session_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["total_readings_generated"] == 6

    del_resp = api_client.delete(f"/api/v1/leakage/simulate/sessions/{session_id}")
    assert del_resp.status_code == 200
    assert api_client.get(f"/api/v1/leakage/simulate/sessions/{session_id}").status_code == 404

import copy
import json
import math
import os
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import joblib
import pandas as pd
from fastapi import status
from fastapi.testclient import TestClient

from app.api.anomalies import get_anomaly_service
from app.main import app
from app.schemas.anomaly import AnomalyDetectionResponse
from app.schemas.prediction import FEATURE_ORDER
from app.services.anomaly_service import (
    AnomalyDetectionService,
    get_default_anomaly_model_path,
)


def row_to_request_payload(row: pd.Series, machine_id: str = "FD001-ANOM-TEST") -> dict:
    return {
        "machine_id": machine_id,
        "cycle": int(row["cycle"]),
        "operating_settings": {
            "setting_1": float(row["setting_1"]),
            "setting_2": float(row["setting_2"]),
            "setting_3": float(row["setting_3"]),
        },
        "sensors": {f"sensor_{i:02d}": float(row[f"sensor_{i:02d}"]) for i in range(1, 22)},
        "sensor_deltas": {
            f"sensor_{i:02d}_delta": float(row[f"sensor_{i:02d}_delta"])
            for i in range(1, 22)
        },
    }


def make_sample_payload(machine_id: str = "FD001-ANOM-001", cycle: int = 100) -> dict:
    return {
        "machine_id": machine_id,
        "cycle": cycle,
        "operating_settings": {
            "setting_1": -0.0007,
            "setting_2": -0.0004,
            "setting_3": 100.0,
        },
        "sensors": {f"sensor_{i:02d}": 500.0 + i for i in range(1, 22)},
        "sensor_deltas": {f"sensor_{i:02d}_delta": 0.05 * i for i in range(1, 22)},
    }


class MockDecisionModel:
    def __init__(self, decision_value: float):
        self.decision_value = decision_value

    def decision_function(self, X):
        return [self.decision_value]


def test_real_artifact_normal_sample_returns_200():
    """Verify real Isolation Forest artifact loads and reproduces Day 5 normal validation sample."""
    repo_root = BASE_DIR.parent
    val_df = pd.read_csv(repo_root / "datasets" / "processed" / "validation_prepared.csv")
    day5_json = json.loads(
        (repo_root / "ml" / "metrics" / "day5_anomaly_detection.json").read_text(
            encoding="utf-8"
        )
    )
    payload = row_to_request_payload(val_df.iloc[0], machine_id="FD001-VAL-ROW0")

    app.dependency_overrides.clear()
    with TestClient(app) as client:
        resp = client.post("/api/v1/anomalies/detect", json=payload)
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        validated = AnomalyDetectionResponse.model_validate(data)

        assert validated.machine_id == "FD001-VAL-ROW0"
        assert validated.model_name == "IsolationForest"
        assert validated.model_version == "1.6.1"
        assert validated.threshold == 0.0
        assert validated.detection_status == "success"
        # Negative anomaly score must be accepted and match Day 5 JSON sample
        assert validated.anomaly_score < 0.0
        assert math.isclose(
            validated.anomaly_score,
            day5_json["inference_sample"]["anomaly_score"],
            rel_tol=1e-9,
        )
        assert validated.is_anomaly is False


def test_real_artifact_anomalous_sample_from_validation_split():
    """Verify real Isolation Forest artifact flags a genuine anomalous validation sample."""
    repo_root = BASE_DIR.parent
    val_df = pd.read_csv(repo_root / "datasets" / "processed" / "validation_prepared.csv")
    bundle = joblib.load(repo_root / "ml" / "models" / "anomaly_isolation_forest.joblib")
    scores = -bundle["model"].decision_function(val_df[list(FEATURE_ORDER)])
    anomalous_indices = [i for i, s in enumerate(scores) if s > bundle["threshold"]]
    assert len(anomalous_indices) > 0, "Expected flagged samples in validation split"

    idx = anomalous_indices[0]
    expected_score = float(scores[idx])
    payload = row_to_request_payload(val_df.iloc[idx], machine_id=f"FD001-VAL-ROW{idx}")

    app.dependency_overrides.clear()
    with TestClient(app) as client:
        resp = client.post("/api/v1/anomalies/detect", json=payload)
        assert resp.status_code == status.HTTP_200_OK
        data = resp.json()
        assert math.isclose(data["anomaly_score"], expected_score, rel_tol=1e-9)
        assert data["anomaly_score"] > data["threshold"]
        assert data["is_anomaly"] is True


def test_threshold_comparison_and_negative_score_semantics():
    """Verify negative decision_function negation and strict > threshold comparison."""
    # decision_function = +0.25 -> anomaly_score = -0.25 <= 0.0 -> False
    normal_service = AnomalyDetectionService(
        model_instance=MockDecisionModel(decision_value=0.25),
        threshold=0.0,
        model_name="IsolationForest",
        model_version="1.6.1",
    )
    app.dependency_overrides[get_anomaly_service] = lambda: normal_service
    try:
        with TestClient(app) as client:
            r1 = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert r1.status_code == 200
            assert r1.json()["anomaly_score"] == -0.25
            assert r1.json()["is_anomaly"] is False
    finally:
        app.dependency_overrides.clear()

    # decision_function = -0.15 -> anomaly_score = +0.15 > 0.0 -> True
    anom_service = AnomalyDetectionService(
        model_instance=MockDecisionModel(decision_value=-0.15),
        threshold=0.0,
        model_name="IsolationForest",
        model_version="1.6.1",
    )
    app.dependency_overrides[get_anomaly_service] = lambda: anom_service
    try:
        with TestClient(app) as client:
            r2 = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert r2.status_code == 200
            assert r2.json()["anomaly_score"] == 0.15
            assert r2.json()["is_anomaly"] is True
    finally:
        app.dependency_overrides.clear()


def test_invalid_46_feature_requests_return_422():
    """Verify missing/extra/non-finite features are rejected with HTTP 422."""
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        # 1. Missing sensor
        p1 = make_sample_payload()
        del p1["sensors"]["sensor_21"]
        assert client.post("/api/v1/anomalies/detect", json=p1).status_code == 422

        # 2. Extra unexpected field
        p2 = make_sample_payload()
        p2["extra_field"] = 123
        assert client.post("/api/v1/anomalies/detect", json=p2).status_code == 422

        # 3. Missing delta
        p3 = make_sample_payload()
        del p3["sensor_deltas"]["sensor_01_delta"]
        assert client.post("/api/v1/anomalies/detect", json=p3).status_code == 422

        # 4. Non-finite string value rejected
        p4 = make_sample_payload()
        p4["sensors"]["sensor_01"] = "NaN"
        assert client.post("/api/v1/anomalies/detect", json=p4).status_code == 422


def test_missing_artifact_returns_503():
    missing_service = AnomalyDetectionService(
        model_artifact_path="non_existent_dir/missing_anomaly.joblib"
    )
    app.dependency_overrides[get_anomaly_service] = lambda: missing_service
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            assert "unavailable" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_invalid_artifact_returns_503():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Non-dict bundle
        bad_path_1 = Path(tmpdir) / "not_a_dict.joblib"
        joblib.dump(["invalid"], bad_path_1)
        s1 = AnomalyDetectionService(model_artifact_path=bad_path_1)
        app.dependency_overrides[get_anomaly_service] = lambda: s1
        try:
            with TestClient(app) as client:
                assert (
                    client.post(
                        "/api/v1/anomalies/detect", json=make_sample_payload()
                    ).status_code
                    == status.HTTP_503_SERVICE_UNAVAILABLE
                )
        finally:
            app.dependency_overrides.clear()

        # 2. Wrong feature ordering
        bad_path_2 = Path(tmpdir) / "wrong_features.joblib"
        joblib.dump(
            {
                "model": MockDecisionModel(0.1),
                "features": list(reversed(FEATURE_ORDER)),
                "threshold": 0.0,
                "model_name": "IsolationForest",
                "model_version": "1.6.1",
            },
            bad_path_2,
        )
        s2 = AnomalyDetectionService(model_artifact_path=bad_path_2)
        app.dependency_overrides[get_anomaly_service] = lambda: s2
        try:
            with TestClient(app) as client:
                assert (
                    client.post(
                        "/api/v1/anomalies/detect", json=make_sample_payload()
                    ).status_code
                    == status.HTTP_503_SERVICE_UNAVAILABLE
                )
        finally:
            app.dependency_overrides.clear()


def test_non_finite_inference_output_returns_500():
    nan_service = AnomalyDetectionService(
        model_instance=MockDecisionModel(decision_value=float("nan")),
        threshold=0.0,
        model_name="IsolationForest",
        model_version="1.6.1",
    )
    app.dependency_overrides[get_anomaly_service] = lambda: nan_service
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert resp.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    finally:
        app.dependency_overrides.clear()


def test_openapi_includes_anomaly_endpoint_and_existing_routes_work():
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        assert "/api/v1/anomalies/detect" in schema["paths"]
        assert "post" in schema["paths"]["/api/v1/anomalies/detect"]
        assert "/api/v1/predictions/rul" in schema["paths"]
        assert "/api/v1/machines" in schema["paths"]
        assert client.get("/api/v1/health").status_code == 200


class CrashingDecisionModel:
    def decision_function(self, X):
        raise RuntimeError("Sensitive internal path C:/secret/weights.bin failed")


def test_exact_threshold_equality_is_not_anomaly():
    """Verify strict > threshold comparison: anomaly_score == threshold returns is_anomaly=False."""
    boundary_service = AnomalyDetectionService(
        model_instance=MockDecisionModel(decision_value=0.0),
        threshold=0.0,
        model_name="IsolationForest",
        model_version="1.6.1",
    )
    app.dependency_overrides[get_anomaly_service] = lambda: boundary_service
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert resp.status_code == status.HTTP_200_OK
            data = resp.json()
            assert data["anomaly_score"] == 0.0
            assert data["threshold"] == 0.0
            assert data["is_anomaly"] is False
    finally:
        app.dependency_overrides.clear()


def test_decision_function_exception_returns_500_without_leaks():
    """Verify internal decision_function crash returns HTTP 500 without leaking exception text or paths."""
    crashing_service = AnomalyDetectionService(
        model_instance=CrashingDecisionModel(),
        threshold=0.0,
        model_name="IsolationForest",
        model_version="1.6.1",
    )
    app.dependency_overrides[get_anomaly_service] = lambda: crashing_service
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
            assert resp.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            body_lower = resp.text.lower()
            assert "secret" not in body_lower
            assert "weights.bin" not in body_lower
            assert "traceback" not in body_lower
    finally:
        app.dependency_overrides.clear()


def test_anomaly_model_artifact_path_env_override():
    """Verify ANOMALY_MODEL_ARTIFACT_PATH overrides default path and missing override returns 503."""
    orig_env = os.environ.get("ANOMALY_MODEL_ARTIFACT_PATH")
    try:
        # 1. Valid override pointing to real artifact
        real_path = BASE_DIR.parent / "ml" / "models" / "anomaly_isolation_forest.joblib"
        os.environ["ANOMALY_MODEL_ARTIFACT_PATH"] = str(real_path)
        resolved = get_default_anomaly_model_path()
        assert resolved == real_path.resolve()

        # 2. Missing explicit override must NOT fall back to default -> returns 503
        missing_path = BASE_DIR.parent / "non_existent_override_model.joblib"
        os.environ["ANOMALY_MODEL_ARTIFACT_PATH"] = str(missing_path)
        resolved_missing = get_default_anomaly_model_path()
        assert resolved_missing == missing_path.resolve()

        override_service = AnomalyDetectionService(model_artifact_path=resolved_missing)
        app.dependency_overrides[get_anomaly_service] = lambda: override_service
        try:
            with TestClient(app) as client:
                resp = client.post("/api/v1/anomalies/detect", json=make_sample_payload())
                assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        finally:
            app.dependency_overrides.clear()
    finally:
        if orig_env is None:
            os.environ.pop("ANOMALY_MODEL_ARTIFACT_PATH", None)
        else:
            os.environ["ANOMALY_MODEL_ARTIFACT_PATH"] = orig_env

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

from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.predictions import get_explanation_service
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models.machine import MachineModel  # noqa: F401
from app.models.prediction_history import PredictionHistoryModel
from app.schemas.prediction import FEATURE_ORDER
from app.services.explanation_service import (
    DEFAULT_RECONSTRUCTION_TOLERANCE,
    SHAPExplanationService,
)
from app.services.inference_service import RULInferenceService


def make_prediction_payload(machine_id: str = "FD001-SHAP-001", cycle: int = 100):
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


def make_canonical_snapshot(cycle: int = 100) -> dict[str, float]:
    snapshot: dict[str, float] = {"cycle": float(cycle)}
    snapshot["setting_1"] = -0.0007
    snapshot["setting_2"] = -0.0004
    snapshot["setting_3"] = 100.0
    for i in range(1, 22):
        snapshot[f"sensor_{i:02d}"] = 500.0 + i
    for i in range(1, 22):
        snapshot[f"sensor_{i:02d}_delta"] = 0.05 * i
    return snapshot


def create_isolated_db():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )
    return test_engine, TestingSessionLocal


def test_explain_existing_prediction_with_real_model():
    """Verify local SHAP explanation for a persisted prediction using real RF model."""
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            pred_resp = client.post(
                "/api/v1/predictions/rul",
                json=make_prediction_payload("FD001-SHAP-001", cycle=100),
            )
            assert pred_resp.status_code == status.HTTP_200_OK
            pred_data = pred_resp.json()

            hist_resp = client.get("/api/v1/predictions/history")
            assert hist_resp.status_code == status.HTTP_200_OK
            prediction_id = hist_resp.json()["items"][0]["id"]

            exp_resp = client.get(f"/api/v1/predictions/{prediction_id}/explanation")
            assert exp_resp.status_code == status.HTTP_200_OK
            exp = exp_resp.json()

            assert exp["prediction_id"] == prediction_id
            assert exp["predicted_rul"] == pred_data["predicted_rul_cycles"]
            assert exp["model_name"] == "RandomForestRegressor"
            assert exp["model_version"] == "1.0.0"
            assert exp["explanation_method"] == "shap.TreeExplainer"
            assert math.isfinite(exp["expected_value"])
            assert exp["base_value"] == exp["expected_value"]

            # All 46 features present in canonical order with finite SHAP values
            contribs = exp["feature_contributions"]
            assert len(contribs) == 46
            assert [c["feature_name"] for c in contribs] == list(FEATURE_ORDER)
            for c in contribs:
                assert math.isfinite(c["feature_value"])
                assert math.isfinite(c["shap_value"])
                assert c["contribution_direction"] in {
                    "increases_predicted_rul",
                    "decreases_predicted_rul",
                    "neutral",
                }

            # Top contributors sorted by absolute SHAP magnitude descending
            pos = exp["top_positive_contributors"]
            neg = exp["top_negative_contributors"]
            assert all(c["shap_value"] > 0 for c in pos)
            assert all(c["shap_value"] < 0 for c in neg)
            assert [abs(c["shap_value"]) for c in pos] == sorted(
                (abs(c["shap_value"]) for c in pos), reverse=True
            )
            assert [abs(c["shap_value"]) for c in neg] == sorted(
                (abs(c["shap_value"]) for c in neg), reverse=True
            )

            # Reconstruction check within documented tolerance
            recon = exp["reconstruction_check"]
            assert recon["passed"] is True
            assert recon["tolerance"] == DEFAULT_RECONSTRUCTION_TOLERANCE
            assert recon["absolute_error"] <= recon["tolerance"]
            assert (
                abs(recon["model_prediction"] - exp["predicted_rul"])
                <= recon["tolerance"]
            )
    finally:
        app.dependency_overrides.clear()


def test_missing_prediction_id_returns_404():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/predictions/999999/explanation")
            assert resp.status_code == status.HTTP_404_NOT_FOUND
            assert "not found" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def _insert_raw_prediction(TestingSessionLocal, snapshot) -> int:
    db = TestingSessionLocal()
    try:
        rec = PredictionHistoryModel(
            machine_id=None,
            engine_id=None,
            predicted_rul_cycles=50.0,
            unit="cycles",
            model_name="RandomForestRegressor",
            model_version="1.0.0",
            cycle=100,
            feature_snapshot=snapshot,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return rec.id
    finally:
        db.close()


def test_missing_or_malformed_feature_snapshot_returns_422():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db

    try:
        id_none = _insert_raw_prediction(TestingSessionLocal, None)
        id_list = _insert_raw_prediction(TestingSessionLocal, [1.0, 2.0])

        with TestClient(app) as client:
            r1 = client.get(f"/api/v1/predictions/{id_none}/explanation")
            assert r1.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

            r2 = client.get(f"/api/v1/predictions/{id_list}/explanation")
            assert r2.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    finally:
        app.dependency_overrides.clear()


def test_non_finite_feature_values_rejected():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db

    try:
        bad_snap = make_canonical_snapshot()
        bad_snap["sensor_01"] = "NaN"  # type: ignore[assignment]
        pred_id = _insert_raw_prediction(TestingSessionLocal, bad_snap)

        # Also test float('nan') directly via service validation
        try:
            nan_snap = make_canonical_snapshot()
            nan_snap["sensor_01"] = float("nan")
            SHAPExplanationService.validate_feature_snapshot(nan_snap)
            raise AssertionError("Expected InvalidFeatureSnapshotError for NaN")
        except Exception as exc:
            assert "non-finite" in str(exc).lower()

        with TestClient(app) as client:
            resp = client.get(f"/api/v1/predictions/{pred_id}/explanation")
            assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    finally:
        app.dependency_overrides.clear()


def test_incorrect_feature_contract_rejected():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db

    try:
        # 1. Missing feature
        missing_snap = make_canonical_snapshot()
        del missing_snap["sensor_21_delta"]
        id_missing = _insert_raw_prediction(TestingSessionLocal, missing_snap)

        # 2. Extra feature
        extra_snap = make_canonical_snapshot()
        extra_snap["unexpected_feature"] = 1.0
        id_extra = _insert_raw_prediction(TestingSessionLocal, extra_snap)

        # 3. Wrong key ordering (cycle moved to end)
        ordered_snap = make_canonical_snapshot()
        cycle_val = ordered_snap.pop("cycle")
        ordered_snap["cycle"] = cycle_val
        id_order = _insert_raw_prediction(TestingSessionLocal, ordered_snap)

        with TestClient(app) as client:
            for pid in (id_missing, id_extra, id_order):
                resp = client.get(f"/api/v1/predictions/{pid}/explanation")
                assert resp.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    finally:
        app.dependency_overrides.clear()


def test_missing_model_returns_503():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    missing_inference = RULInferenceService(
        model_artifact_path="non_existent_dir/missing_model.joblib"
    )
    missing_explainer = SHAPExplanationService(inference_service=missing_inference)

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_explanation_service] = lambda: missing_explainer

    try:
        pred_id = _insert_raw_prediction(TestingSessionLocal, make_canonical_snapshot())
        with TestClient(app) as client:
            resp = client.get(f"/api/v1/predictions/{pred_id}/explanation")
            assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            assert "unavailable" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_global_importance_returns_verified_artifact_data():
    """Verify global SHAP importance endpoint parses and returns verified 46-feature artifact."""
    sample_global_artifact = {
        "dataset": "NASA C-MAPSS FD001",
        "model_name": "RandomForestRegressor",
        "model_version": "1.0.0",
        "explanation_method": "shap.TreeExplainer",
        "importance_type": "mean_abs_shap",
        "global_feature_importance": [
            {
                "feature_name": feat,
                "mean_abs_shap": round(10.0 - idx * 0.1, 4),
                "rank": idx + 1,
            }
            for idx, feat in enumerate(FEATURE_ORDER)
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        artifact_file = Path(tmpdir) / "day6_shap_importance.json"
        artifact_file.write_text(json.dumps(sample_global_artifact), encoding="utf-8")

        service = SHAPExplanationService(
            inference_service=RULInferenceService(),
            global_importance_path=artifact_file,
        )
        app.dependency_overrides.clear()
        app.dependency_overrides[get_explanation_service] = lambda: service

        try:
            with TestClient(app) as client:
                resp = client.get("/api/v1/explanations/feature-importance")
                assert resp.status_code == status.HTTP_200_OK
                data = resp.json()
                assert data["feature_count"] == 46
                assert data["model_name"] == "RandomForestRegressor"
                assert data["model_version"] == "1.0.0"
                assert data["importance_type"] == "mean_abs_shap"
                assert len(data["feature_importance"]) == 46
                assert data["feature_importance"][0]["feature_name"] == "cycle"
                assert data["feature_importance"][0]["importance_value"] == 10.0
                assert data["feature_importance"][0]["rank"] == 1
        finally:
            app.dependency_overrides.clear()


def test_missing_global_artifact_returns_503():
    """Verify missing Day 6 global SHAP artifact returns HTTP 503."""
    service = SHAPExplanationService(
        inference_service=RULInferenceService(),
        global_importance_path="non_existent_dir/missing_global_shap.json",
    )
    app.dependency_overrides.clear()
    app.dependency_overrides[get_explanation_service] = lambda: service

    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/explanations/feature-importance")
            assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            assert "not yet available" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()

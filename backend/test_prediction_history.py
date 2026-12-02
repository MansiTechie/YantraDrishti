import copy
import os
import sys
from pathlib import Path

# Ensure backend directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi import status
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.predictions import get_inference_service
from app.db.base import Base
from app.db.session import get_db
from app.main import app
from app.models.machine import MachineModel  # noqa: F401
from app.models.prediction_history import PredictionHistoryModel
from app.repositories.machine_repository import (
    DatabaseUnavailableError,
    MachineRepository,
)
from app.repositories.prediction_history_repository import (
    PredictionHistoryRepository,
)
from app.services.inference_service import RULInferenceService
from app.services.prediction_history_service import (
    PredictionHistoryService,
    get_prediction_history_service,
)


def make_prediction_payload(machine_id: str = "FD001-ENGINE-001", cycle: int = 100):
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


def make_machine_payload(machine_id: str = "FD001-ENGINE-001", engine_id: int = 1):
    return {
        "identity": {
            "machine_id": machine_id,
            "source_dataset": "NASA_CMAPSS_FD001",
            "engine_id": engine_id,
        },
        "telemetry": {
            "cycle": 100,
            "operating_settings": {
                "setting_1": -0.0007,
                "setting_2": -0.0004,
                "setting_3": 100.0,
            },
            "sensors": {
                "sensor_01": 518.67,
                "sensor_02": 641.82,
            },
        },
        "predictions": {
            "predicted_rul_cycles": None,
            "anomaly_score": None,
            "health_status": "unknown",
        },
        "replay": {
            "status": "idle",
            "sequence_number": 100,
            "timestamp": None,
        },
    }


class MockRULModel:
    def __init__(self, return_val: float = 87.5):
        self.return_val = return_val

    def predict(self, X):
        return [self.return_val]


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


def test_prediction_history_table_created():
    test_engine, _ = create_isolated_db()
    inspector = inspect(test_engine)
    tables = inspector.get_table_names()
    assert "prediction_history" in tables

    columns = {col["name"] for col in inspector.get_columns("prediction_history")}
    expected = {
        "id",
        "machine_id",
        "engine_id",
        "predicted_rul_cycles",
        "unit",
        "model_name",
        "model_version",
        "cycle",
        "feature_snapshot",
        "created_at",
    }
    assert expected.issubset(columns)


def test_empty_history_retrieval():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/predictions/history")
            assert resp.status_code == status.HTTP_200_OK
            data = resp.json()
            assert data == {"items": [], "total": 0, "skip": 0, "limit": 50}

            # Register machine with no predictions yet
            reg_resp = client.post(
                "/api/v1/machines", json=make_machine_payload("FD001-EMPTY-001", 7)
            )
            assert reg_resp.status_code == status.HTTP_201_CREATED

            mach_hist = client.get("/api/v1/machines/FD001-EMPTY-001/predictions")
            assert mach_hist.status_code == status.HTTP_200_OK
            assert mach_hist.json() == {"items": [], "total": 0, "skip": 0, "limit": 50}
    finally:
        app.dependency_overrides.clear()


def test_unknown_machine_history_returns_404():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            resp = client.get("/api/v1/machines/NON-EXISTENT-999/predictions")
            assert resp.status_code == status.HTTP_404_NOT_FOUND
            assert "not found" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_prediction_persistence_and_machine_association():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    mock_service = RULInferenceService(
        model_instance=MockRULModel(return_val=94.25),
        model_name="RandomForestRegressor",
        model_version="1.0.0",
    )
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_inference_service] = lambda: mock_service

    try:
        with TestClient(app) as client:
            # 1. Register machine FD001-ENGINE-001 (engine_id=1)
            reg_resp = client.post(
                "/api/v1/machines", json=make_machine_payload("FD001-ENGINE-001", 1)
            )
            assert reg_resp.status_code == status.HTTP_201_CREATED

            # 2. Run prediction for registered machine -> preserves RULPredictionResponse contract
            pred_resp = client.post(
                "/api/v1/predictions/rul",
                json=make_prediction_payload("FD001-ENGINE-001", cycle=120),
            )
            assert pred_resp.status_code == status.HTTP_200_OK
            pred_data = pred_resp.json()
            assert pred_data == {
                "machine_id": "FD001-ENGINE-001",
                "predicted_rul_cycles": 94.25,
                "unit": "cycles",
                "model_name": "RandomForestRegressor",
                "model_version": "1.0.0",
                "prediction_status": "success",
            }

            # 3. Run prediction for unregistered machine -> must NOT invent machine record or FK
            unreg_resp = client.post(
                "/api/v1/predictions/rul",
                json=make_prediction_payload("UNREGISTERED-ENGINE", cycle=45),
            )
            assert unreg_resp.status_code == status.HTTP_200_OK

            # Confirm unregistered machine was NOT created in machines table
            machines_resp = client.get("/api/v1/machines")
            assert len(machines_resp.json()) == 1
            assert machines_resp.json()[0]["identity"]["machine_id"] == "FD001-ENGINE-001"

            # 4. Retrieve full prediction history
            hist_resp = client.get("/api/v1/predictions/history")
            assert hist_resp.status_code == status.HTTP_200_OK
            hist_data = hist_resp.json()
            assert hist_data["total"] == 2
            assert len(hist_data["items"]) == 2

            # Newest first: unregistered prediction (cycle 45), then registered (cycle 120)
            latest = hist_data["items"][0]
            assert latest["machine_id"] is None
            assert latest["engine_id"] is None
            assert latest["cycle"] == 45
            assert latest["predicted_rul_cycles"] == 94.25
            assert latest["model_version"] == "1.0.0"
            assert len(latest["feature_snapshot"]) == 46

            registered = hist_data["items"][1]
            assert registered["machine_id"] == "FD001-ENGINE-001"
            assert registered["engine_id"] == 1
            assert registered["cycle"] == 120

            # 5. Machine-wise retrieval returns only FD001-ENGINE-001's prediction
            mach_hist = client.get("/api/v1/machines/FD001-ENGINE-001/predictions")
            assert mach_hist.status_code == status.HTTP_200_OK
            mach_data = mach_hist.json()
            assert mach_data["total"] == 1
            assert len(mach_data["items"]) == 1
            assert mach_data["items"][0]["machine_id"] == "FD001-ENGINE-001"
            assert mach_data["items"][0]["engine_id"] == 1
            assert mach_data["items"][0]["cycle"] == 120
    finally:
        app.dependency_overrides.clear()


def test_pagination_for_history_and_machine_predictions():
    _, TestingSessionLocal = create_isolated_db()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    mock_service = RULInferenceService(
        model_instance=MockRULModel(return_val=50.0),
        model_name="RandomForestRegressor",
        model_version="1.0.0",
    )
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_inference_service] = lambda: mock_service

    try:
        with TestClient(app) as client:
            client.post(
                "/api/v1/machines", json=make_machine_payload("FD001-PAG-001", 10)
            )
            client.post(
                "/api/v1/machines", json=make_machine_payload("FD001-PAG-002", 20)
            )

            for c in range(1, 6):
                assert (
                    client.post(
                        "/api/v1/predictions/rul",
                        json=make_prediction_payload("FD001-PAG-001", cycle=c),
                    ).status_code
                    == 200
                )
            assert (
                client.post(
                    "/api/v1/predictions/rul",
                    json=make_prediction_payload("FD001-PAG-002", cycle=99),
                ).status_code
                == 200
            )

            # Global pagination
            page1 = client.get("/api/v1/predictions/history?skip=0&limit=2").json()
            assert page1["total"] == 6
            assert len(page1["items"]) == 2
            assert page1["items"][0]["cycle"] == 99
            assert page1["items"][1]["cycle"] == 5

            page2 = client.get("/api/v1/predictions/history?skip=2&limit=2").json()
            assert page2["total"] == 6
            assert [item["cycle"] for item in page2["items"]] == [4, 3]

            # Machine-wise pagination
            m_page = client.get(
                "/api/v1/machines/FD001-PAG-001/predictions?skip=1&limit=2"
            ).json()
            assert m_page["total"] == 5
            assert [item["cycle"] for item in m_page["items"]] == [4, 3]
    finally:
        app.dependency_overrides.clear()


def test_persistence_across_sessions():
    _, TestingSessionLocal = create_isolated_db()

    # Session 1: persist machine and prediction
    db1 = TestingSessionLocal()
    try:
        machine_repo = MachineRepository(db1)
        history_repo = PredictionHistoryRepository(db1)
        service = PredictionHistoryService(history_repo, machine_repo)

        from app.schemas.machine import MachineState
        from app.schemas.prediction import RULPredictionRequest, RULPredictionResponse

        machine_repo.create(
            MachineState.model_validate(make_machine_payload("FD001-PERSIST-01", 12))
        )
        req = RULPredictionRequest.model_validate(
            make_prediction_payload("FD001-PERSIST-01", cycle=77)
        )
        resp = RULPredictionResponse(
            machine_id="FD001-PERSIST-01",
            predicted_rul_cycles=63.4,
            model_name="RandomForestRegressor",
            model_version="1.0.0",
        )
        service.record_prediction(req, resp)
    finally:
        db1.close()

    # Session 2: fresh session verifies persisted record
    db2 = TestingSessionLocal()
    try:
        machine_repo2 = MachineRepository(db2)
        history_repo2 = PredictionHistoryRepository(db2)
        service2 = PredictionHistoryService(history_repo2, machine_repo2)

        result = service2.get_machine_history("FD001-PERSIST-01")
        assert result.total == 1
        assert result.items[0].machine_id == "FD001-PERSIST-01"
        assert result.items[0].engine_id == 12
        assert result.items[0].cycle == 77
        assert result.items[0].predicted_rul_cycles == 63.4
    finally:
        db2.close()


def test_database_write_failure_does_not_claim_persistence():
    class FailingHistoryService:
        def record_prediction(self, request, response):
            raise DatabaseUnavailableError("Simulated DB failure")

    mock_service = RULInferenceService(
        model_instance=MockRULModel(return_val=75.0),
        model_name="RandomForestRegressor",
        model_version="1.0.0",
    )
    app.dependency_overrides[get_inference_service] = lambda: mock_service
    app.dependency_overrides[get_prediction_history_service] = (
        lambda: FailingHistoryService()
    )

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/predictions/rul",
                json=make_prediction_payload("FD001-ENGINE-001", cycle=10),
            )
            assert resp.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
            assert "persisted" in resp.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_real_random_forest_inference_and_persistence():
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
            client.post(
                "/api/v1/machines", json=make_machine_payload("FD001-REAL-001", 3)
            )
            resp = client.post(
                "/api/v1/predictions/rul",
                json=make_prediction_payload("FD001-REAL-001", cycle=100),
            )
            assert resp.status_code == status.HTTP_200_OK
            data = resp.json()
            assert data["model_name"] == "RandomForestRegressor"
            assert data["model_version"] == "1.0.0"

            hist = client.get("/api/v1/machines/FD001-REAL-001/predictions").json()
            assert hist["total"] == 1
            assert hist["items"][0]["predicted_rul_cycles"] == data["predicted_rul_cycles"]
            assert hist["items"][0]["model_version"] == "1.0.0"
    finally:
        app.dependency_overrides.clear()

import math
import os
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from app.schemas.anomaly import AnomalyDetectionResponse
from app.schemas.prediction import FEATURE_ORDER, RULPredictionRequest
from app.services.feature_service import extract_feature_vector


class AnomalyModelUnavailableError(Exception):
    """Raised when the anomaly model artifact is missing, invalid, or cannot be loaded."""
    pass


class InvalidAnomalyScoreError(Exception):
    """Raised when the anomaly model produces a non-finite or malformed score."""
    pass


def get_default_anomaly_model_path() -> Optional[Path]:
    """
    Resolves the Isolation Forest artifact path from ANOMALY_MODEL_ARTIFACT_PATH
    or the default repository path ml/models/anomaly_isolation_forest.joblib.
    """
    env_path = os.getenv("ANOMALY_MODEL_ARTIFACT_PATH")
    if env_path:
        return Path(env_path).resolve()

    repo_root = Path(__file__).resolve().parents[3]
    repo_artifact = (
        repo_root / "ml" / "models" / "anomaly_isolation_forest.joblib"
    ).resolve()
    if repo_artifact.is_file():
        return repo_artifact

    cwd_artifact = Path("ml/models/anomaly_isolation_forest.joblib").resolve()
    if cwd_artifact.is_file():
        return cwd_artifact

    return None


class AnomalyDetectionService:
    """
    Stateless anomaly detection service using the Day 5 Isolation Forest artifact.
    Lazily loads and caches the joblib bundle without modifying or retraining it.
    """

    def __init__(
        self,
        model_artifact_path: Optional[Path | str] = None,
        model_instance: Optional[Any] = None,
        threshold: Optional[float] = None,
        model_name: Optional[str] = None,
        model_version: Optional[str] = None,
        score_direction: str = "Higher score = more anomalous",
    ):
        self.artifact_path: Optional[Path] = (
            Path(model_artifact_path) if model_artifact_path is not None else None
        )
        self._model: Optional[Any] = model_instance
        self._threshold: Optional[float] = threshold
        self._model_name: Optional[str] = model_name
        self._model_version: Optional[str] = model_version
        self._score_direction: str = score_direction
        self._load_lock = threading.Lock()

    def load_model(self) -> None:
        """
        Loads and validates the Isolation Forest joblib bundle from disk
        using thread-safe double-checked locking.
        """
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return

            if self.artifact_path is None:
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact path is not configured."
                )

            if not self.artifact_path.is_file():
                raise AnomalyModelUnavailableError(
                    f"Anomaly model artifact not found at '{self.artifact_path}'."
                )

            try:
                import joblib

                bundle = joblib.load(self.artifact_path)
            except Exception as exc:
                raise AnomalyModelUnavailableError(
                    f"Failed to load anomaly model artifact: {exc}"
                ) from exc

            if not isinstance(bundle, dict):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact must be a dictionary bundle."
                )

            model = bundle.get("model")
            if (
                model is None
                or not hasattr(model, "decision_function")
                or not callable(model.decision_function)
            ):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact does not provide a callable 'decision_function' method."
                )

            saved_features = bundle.get("features")
            if not isinstance(saved_features, (list, tuple)) or list(
                saved_features
            ) != list(FEATURE_ORDER):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact features do not match canonical 46-feature FEATURE_ORDER."
                )

            raw_threshold = bundle.get("threshold")
            if isinstance(raw_threshold, bool) or not isinstance(
                raw_threshold, (int, float)
            ):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact threshold must be a finite number."
                )
            threshold_val = float(raw_threshold)
            if not math.isfinite(threshold_val):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact threshold is non-finite."
                )

            model_name = bundle.get("model_name")
            model_version = bundle.get("model_version")
            if (
                not isinstance(model_name, str)
                or not model_name.strip()
                or not isinstance(model_version, str)
                or not model_version.strip()
            ):
                raise AnomalyModelUnavailableError(
                    "Anomaly model artifact is missing valid model_name or model_version metadata."
                )

            score_direction = bundle.get("score_direction")
            if isinstance(score_direction, str) and score_direction.strip():
                self._score_direction = score_direction

            # Publish metadata and threshold before making self._model visible
            self._threshold = threshold_val
            self._model_name = model_name
            self._model_version = model_version
            self._model = model

    def detect(self, request: RULPredictionRequest) -> AnomalyDetectionResponse:
        """
        Computes anomaly score and anomaly flag for a validated 46-feature request.
        """
        if self._model is None:
            self.load_model()

        if (
            self._threshold is None
            or not math.isfinite(self._threshold)
            or not self._model_name
            or not self._model_version
        ):
            raise AnomalyModelUnavailableError(
                "Anomaly detection model metadata or threshold is incomplete."
            )

        features = extract_feature_vector(request)
        frame = pd.DataFrame([features], columns=list(FEATURE_ORDER))

        try:
            raw_decision = self._model.decision_function(frame)
            decision_val = float(
                raw_decision[0]
                if hasattr(raw_decision, "__getitem__")
                else raw_decision
            )
        except Exception as exc:
            raise InvalidAnomalyScoreError(
                f"Anomaly detection execution failed: {exc}"
            ) from exc

        anomaly_score = -decision_val
        if not math.isfinite(anomaly_score):
            raise InvalidAnomalyScoreError(
                f"Anomaly model returned non-finite score: {anomaly_score}"
            )

        is_anomaly = bool(anomaly_score > self._threshold)

        return AnomalyDetectionResponse(
            machine_id=request.machine_id,
            anomaly_score=anomaly_score,
            is_anomaly=is_anomaly,
            threshold=self._threshold,
            score_direction=self._score_direction,
            model_name=self._model_name,
            model_version=self._model_version,
            detection_status="success",
        )

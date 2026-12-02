import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.models.prediction_history import PredictionHistoryModel
from app.schemas.explanation import (
    FeatureContribution,
    GlobalFeatureImportanceItem,
    GlobalFeatureImportanceResponse,
    PredictionExplanationResponse,
    ReconstructionCheck,
)
from app.schemas.prediction import FEATURE_ORDER
from app.services.inference_service import (
    ModelUnavailableError,
    RULInferenceService,
)

logger = logging.getLogger(__name__)

DEFAULT_RECONSTRUCTION_TOLERANCE = 1e-4


class ExplanationError(Exception):
    """Base exception for SHAP explanation errors."""
    pass


class InvalidFeatureSnapshotError(ExplanationError):
    """Raised when a saved prediction's feature_snapshot is missing or violates the 46-feature contract."""
    pass


class ExplanationUnavailableError(ExplanationError):
    """Raised when the model, SHAP explainer, or model version cannot satisfy the explanation request."""
    pass


class ExplanationComputationError(ExplanationError):
    """Raised when SHAP computation or additivity/reconstruction validation fails."""
    pass


class GlobalImportanceUnavailableError(ExplanationError):
    """Raised when the verified global SHAP importance artifact is missing or invalid."""
    pass


def get_default_global_shap_path() -> Optional[Path]:
    """
    Resolves the verified Day 6 global SHAP importance JSON artifact path if present.
    """
    env_path = os.getenv("GLOBAL_SHAP_IMPORTANCE_PATH")
    if env_path:
        p = Path(env_path).resolve()
        if p.is_file():
            return p
        return None

    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "ml" / "metrics" / "day6_shap_importance.json",
        repo_root / "ml" / "metrics" / "day6_global_shap_importance.json",
        repo_root / "ml" / "metrics" / "day6_shap_global_importance.json",
        repo_root / "ml" / "metrics" / "day6_shap_explainability.json",
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved

    return None


class SHAPExplanationService:
    """
    Dedicated SHAP explainability service for the production Random Forest RUL model.
    Loads the model via the existing RULInferenceService and lazily caches a
    SHAP TreeExplainer instance across requests.
    """

    def __init__(
        self,
        inference_service: RULInferenceService,
        global_importance_path: Optional[Path | str] = None,
        reconstruction_tolerance: float = DEFAULT_RECONSTRUCTION_TOLERANCE,
        top_k: int = 10,
    ):
        self.inference_service = inference_service
        self._global_importance_path: Optional[Path] = (
            Path(global_importance_path)
            if global_importance_path is not None
            else None
        )
        self._has_explicit_global_path = global_importance_path is not None
        self.reconstruction_tolerance = reconstruction_tolerance
        self.top_k = top_k
        self._explainer: Optional[Any] = None
        self._explainer_model_ref: Optional[Any] = None

    def _get_explainer(self):
        """
        Ensures the production model is loaded via inference_service and returns
        a lazily initialized, cached SHAP TreeExplainer instance.
        """
        try:
            if self.inference_service._model is None:
                self.inference_service.load_model()
        except ModelUnavailableError as exc:
            raise ExplanationUnavailableError(str(exc)) from exc

        model = self.inference_service._model
        if model is None:
            raise ExplanationUnavailableError(
                "Production RUL model is not loaded for SHAP explanation."
            )

        if self._explainer is not None and self._explainer_model_ref is model:
            return self._explainer

        try:
            import shap
        except ImportError as exc:
            raise ExplanationUnavailableError(
                "SHAP library is not installed in the backend environment."
            ) from exc

        try:
            self._explainer = shap.TreeExplainer(model)
            self._explainer_model_ref = model
            return self._explainer
        except Exception as exc:
            self._explainer = None
            self._explainer_model_ref = None
            raise ExplanationUnavailableError(
                f"Failed to initialize SHAP TreeExplainer for model: {exc}"
            ) from exc

    @staticmethod
    def validate_feature_snapshot(snapshot: Any) -> list[float]:
        """
        Validates that a persisted feature_snapshot is a dictionary containing
        the exact 46 features in canonical FEATURE_ORDER with finite numeric values.
        """
        if not isinstance(snapshot, dict):
            raise InvalidFeatureSnapshotError(
                "Prediction feature_snapshot is missing or malformed."
            )

        snapshot_keys = list(snapshot.keys())
        expected_keys = list(FEATURE_ORDER)

        if snapshot_keys != expected_keys:
            missing = set(expected_keys) - set(snapshot_keys)
            extra = set(snapshot_keys) - set(expected_keys)
            if missing or extra:
                raise InvalidFeatureSnapshotError(
                    f"Feature snapshot does not match the 46-feature contract. "
                    f"Missing: {sorted(missing)}, Extra: {sorted(extra)}."
                )
            raise InvalidFeatureSnapshotError(
                "Feature snapshot key ordering does not match canonical FEATURE_ORDER."
            )

        vector: list[float] = []
        for name in expected_keys:
            raw_val = snapshot[name]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise InvalidFeatureSnapshotError(
                    f"Feature '{name}' must be a finite numeric value."
                )
            val = float(raw_val)
            if not math.isfinite(val):
                raise InvalidFeatureSnapshotError(
                    f"Non-finite value in feature '{name}': {val}."
                )
            vector.append(val)

        return vector

    def explain_prediction(
        self, prediction: PredictionHistoryModel
    ) -> PredictionExplanationResponse:
        """
        Computes and validates a local SHAP explanation for a persisted prediction record.
        """
        vector = self.validate_feature_snapshot(prediction.feature_snapshot)
        explainer = self._get_explainer()
        model = self.inference_service._model

        # Verify model metadata consistency against saved prediction
        loaded_name = self.inference_service._model_name
        loaded_version = self.inference_service._model_version
        if (
            loaded_name != prediction.model_name
            or loaded_version != prediction.model_version
        ):
            raise ExplanationUnavailableError(
                f"Loaded model ({loaded_name} v{loaded_version}) does not match "
                f"saved prediction model ({prediction.model_name} v{prediction.model_version})."
            )

        # Build 2D input preserving feature names when supported by the model
        if hasattr(model, "feature_names_in_"):
            import pandas as pd

            model_input: Any = pd.DataFrame([vector], columns=list(FEATURE_ORDER))
        else:
            model_input = [vector]

        try:
            raw_pred = model.predict(model_input)
            model_prediction = float(
                raw_pred[0] if hasattr(raw_pred, "__getitem__") else raw_pred
            )
            if not math.isfinite(model_prediction):
                raise ExplanationComputationError(
                    f"Model produced non-finite prediction during explanation: {model_prediction}"
                )

            raw_shap = explainer.shap_values(model_input)
            raw_expected = explainer.expected_value
        except ExplanationComputationError:
            raise
        except Exception as exc:
            raise ExplanationComputationError(
                f"SHAP explanation computation failed: {exc}"
            ) from exc

        # Normalize SHAP output dimensions
        shap_arr = np.asarray(raw_shap, dtype=float)
        if shap_arr.ndim == 2 and shap_arr.shape[0] == 1:
            shap_vec = shap_arr[0]
        elif shap_arr.ndim == 1:
            shap_vec = shap_arr
        else:
            shap_vec = shap_arr.reshape(-1)

        if shap_vec.shape[0] != len(FEATURE_ORDER):
            raise ExplanationComputationError(
                f"Expected {len(FEATURE_ORDER)} SHAP values, got {shap_vec.shape[0]}."
            )

        expected_arr = np.asarray(raw_expected, dtype=float).reshape(-1)
        if expected_arr.size == 0:
            raise ExplanationComputationError("SHAP explainer returned empty expected_value.")
        expected_value = float(expected_arr[0])

        if not math.isfinite(expected_value) or not bool(np.isfinite(shap_vec).all()):
            raise ExplanationComputationError(
                "SHAP explainer produced non-finite expected_value or feature attributions."
            )

        # Validate additivity / reconstruction
        reconstructed_prediction = float(expected_value + float(np.sum(shap_vec)))
        abs_error = float(abs(model_prediction - reconstructed_prediction))
        reconstruction_passed = abs_error <= self.reconstruction_tolerance

        if not reconstruction_passed:
            raise ExplanationComputationError(
                f"SHAP additivity check failed: |{model_prediction:.6f} - {reconstructed_prediction:.6f}| "
                f"= {abs_error:.6e} > tolerance {self.reconstruction_tolerance:.6e}."
            )

        contributions: list[FeatureContribution] = []
        for idx, feature_name in enumerate(FEATURE_ORDER):
            val = vector[idx]
            sv = float(shap_vec[idx])
            if sv > 0.0:
                direction = "increases_predicted_rul"
            elif sv < 0.0:
                direction = "decreases_predicted_rul"
            else:
                direction = "neutral"

            contributions.append(
                FeatureContribution(
                    feature_name=feature_name,
                    feature_value=val,
                    shap_value=sv,
                    contribution_direction=direction,
                )
            )

        top_positive = sorted(
            (c for c in contributions if c.shap_value > 0.0),
            key=lambda c: abs(c.shap_value),
            reverse=True,
        )[: self.top_k]

        top_negative = sorted(
            (c for c in contributions if c.shap_value < 0.0),
            key=lambda c: abs(c.shap_value),
            reverse=True,
        )[: self.top_k]

        return PredictionExplanationResponse(
            prediction_id=prediction.id,
            predicted_rul=float(prediction.predicted_rul_cycles),
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            expected_value=expected_value,
            base_value=expected_value,
            feature_contributions=contributions,
            top_positive_contributors=top_positive,
            top_negative_contributors=top_negative,
            reconstruction_check=ReconstructionCheck(
                model_prediction=model_prediction,
                reconstructed_prediction=reconstructed_prediction,
                absolute_error=abs_error,
                tolerance=self.reconstruction_tolerance,
                passed=reconstruction_passed,
            ),
            explanation_method="shap.TreeExplainer",
        )

    def get_global_feature_importance(self) -> GlobalFeatureImportanceResponse:
        """
        Loads and validates the verified Day 6 ML global SHAP feature importance JSON.
        Raises GlobalImportanceUnavailableError if the artifact is missing or invalid.
        """
        artifact_path = (
            self._global_importance_path
            if self._has_explicit_global_path
            else get_default_global_shap_path()
        )
        if artifact_path is None or not artifact_path.is_file():
            raise GlobalImportanceUnavailableError(
                "Verified global SHAP feature importance artifact is not yet available."
            )

        try:
            raw_data = json.loads(artifact_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise GlobalImportanceUnavailableError(
                f"Failed to parse global SHAP importance artifact: {exc}"
            ) from exc

        if not isinstance(raw_data, dict):
            raise GlobalImportanceUnavailableError(
                "Global SHAP importance artifact must be a JSON object."
            )

        raw_items = (
            raw_data.get("global_feature_importance")
            or raw_data.get("feature_importance")
            or raw_data.get("global_importance")
            or raw_data.get("importances")
        )
        if not isinstance(raw_items, list):
            raise GlobalImportanceUnavailableError(
                "Global SHAP importance artifact does not contain a valid feature importance list."
            )

        parsed_items: list[GlobalFeatureImportanceItem] = []
        seen_features: set[str] = set()

        for idx, entry in enumerate(raw_items, start=1):
            if not isinstance(entry, dict):
                raise GlobalImportanceUnavailableError(
                    "Malformed entry in global SHAP feature importance list."
                )

            feat_name = entry.get("feature_name") or entry.get("feature")
            raw_val = (
                entry.get("importance_value")
                if "importance_value" in entry
                else entry.get("mean_abs_shap")
                if "mean_abs_shap" in entry
                else entry.get("shap_importance")
                if "shap_importance" in entry
                else entry.get("importance")
            )
            rank_val = entry.get("rank", idx)

            if not isinstance(feat_name, str) or feat_name not in FEATURE_ORDER:
                raise GlobalImportanceUnavailableError(
                    f"Unknown or invalid feature name in global SHAP artifact: '{feat_name}'."
                )
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise GlobalImportanceUnavailableError(
                    f"Non-numeric importance value for feature '{feat_name}'."
                )
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                raise GlobalImportanceUnavailableError(
                    f"Invalid non-finite or negative importance value for feature '{feat_name}'."
                )

            seen_features.add(feat_name)
            parsed_items.append(
                GlobalFeatureImportanceItem(
                    feature_name=feat_name,
                    importance_value=val,
                    rank=int(rank_val),
                )
            )

        if seen_features != set(FEATURE_ORDER) or len(parsed_items) != len(FEATURE_ORDER):
            raise GlobalImportanceUnavailableError(
                f"Global SHAP importance artifact must cover all {len(FEATURE_ORDER)} canonical features."
            )

        known_keys = {
            "dataset",
            "model_name",
            "model_version",
            "explanation_method",
            "explainer",
            "importance_type",
            "global_feature_importance",
            "feature_importance",
            "global_importance",
            "importances",
            "feature_count",
        }
        extra_meta = {k: v for k, v in raw_data.items() if k not in known_keys}

        return GlobalFeatureImportanceResponse(
            dataset=raw_data.get("dataset"),
            model_name=raw_data.get("model_name"),
            model_version=raw_data.get("model_version"),
            explanation_method=raw_data.get("explanation_method")
            or raw_data.get("explainer")
            or "shap.TreeExplainer",
            importance_type=raw_data.get("importance_type") or "mean_abs_shap",
            feature_count=len(parsed_items),
            feature_importance=parsed_items,
            metadata=extra_meta,
        )

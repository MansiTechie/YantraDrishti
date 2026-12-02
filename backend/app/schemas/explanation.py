from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class FeatureContribution(BaseModel):
    """SHAP contribution of a single feature relative to the model's expected output."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(min_length=1)
    feature_value: float = Field(allow_inf_nan=False)
    shap_value: float = Field(allow_inf_nan=False)
    contribution_direction: Literal[
        "increases_predicted_rul",
        "decreases_predicted_rul",
        "neutral",
    ]


class ReconstructionCheck(BaseModel):
    """Verifies SHAP additivity: expected_value + sum(shap_values) == model_prediction."""

    model_config = ConfigDict(extra="forbid")

    model_prediction: float = Field(allow_inf_nan=False)
    reconstructed_prediction: float = Field(allow_inf_nan=False)
    absolute_error: float = Field(ge=0.0, allow_inf_nan=False)
    tolerance: float = Field(gt=0.0, allow_inf_nan=False)
    passed: bool


class PredictionExplanationResponse(BaseModel):
    """Local SHAP explanation for a persisted RUL prediction."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: int
    predicted_rul: float = Field(ge=0.0, allow_inf_nan=False)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    expected_value: float = Field(allow_inf_nan=False)
    base_value: float = Field(allow_inf_nan=False)
    feature_contributions: list[FeatureContribution]
    top_positive_contributors: list[FeatureContribution]
    top_negative_contributors: list[FeatureContribution]
    reconstruction_check: ReconstructionCheck
    explanation_method: str = "shap.TreeExplainer"
    interpretation_note: str = (
        "SHAP values quantify how each feature moves the model's predicted RUL "
        "relative to its expected (base) output. They reflect model behavior "
        "and do not establish physical causality."
    )


class GlobalFeatureImportanceItem(BaseModel):
    """Single feature entry in the global SHAP feature importance ranking."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str = Field(min_length=1)
    importance_value: float = Field(ge=0.0, allow_inf_nan=False)
    rank: int = Field(ge=1)


class GlobalFeatureImportanceResponse(BaseModel):
    """Verified global SHAP feature importance artifact response."""

    model_config = ConfigDict(extra="forbid")

    dataset: Optional[str] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    explanation_method: str = "shap.TreeExplainer"
    importance_type: str = "mean_abs_shap"
    feature_count: int = Field(ge=46, le=46)
    feature_importance: list[GlobalFeatureImportanceItem]
    metadata: dict[str, Any] = Field(default_factory=dict)
    interpretation_note: str = (
        "Global SHAP importance reflects average absolute feature attribution "
        "magnitude across evaluated samples for the model, not tree impurity "
        "importance and not physical causality."
    )

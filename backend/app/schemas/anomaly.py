from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnomalyDetectionResponse(BaseModel):
    """Response schema for Isolation Forest anomaly detection."""

    model_config = ConfigDict(extra="forbid")

    machine_id: str = Field(min_length=1)
    anomaly_score: float = Field(allow_inf_nan=False)
    is_anomaly: bool
    threshold: float = Field(allow_inf_nan=False)
    score_direction: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    detection_status: Literal["success"] = "success"
    interpretation_note: str = (
        "Unsupervised anomaly score computed as negative IsolationForest "
        "decision_function; higher score means more anomalous (anomaly_score > "
        "threshold triggers is_anomaly=true). Not a calibrated probability and "
        "does not confirm an actual machine failure."
    )

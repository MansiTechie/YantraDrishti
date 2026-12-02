import logging
from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.anomaly import AnomalyDetectionResponse
from app.schemas.prediction import RULPredictionRequest
from app.services.anomaly_service import (
    AnomalyDetectionService,
    AnomalyModelUnavailableError,
    InvalidAnomalyScoreError,
    get_default_anomaly_model_path,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/anomalies",
    tags=["Anomalies"],
)

_default_anomaly_service = AnomalyDetectionService(
    model_artifact_path=get_default_anomaly_model_path()
)


def get_anomaly_service() -> AnomalyDetectionService:
    """Dependency provider returning the active AnomalyDetectionService instance."""
    return _default_anomaly_service


@router.post(
    "/detect",
    response_model=AnomalyDetectionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Anomaly detection successfully computed."},
        422: {"description": "Validation Error (invalid or missing request features)."},
        500: {"description": "Internal error during anomaly detection."},
        503: {"description": "Isolation Forest anomaly model is currently unavailable."},
    },
)
def detect_anomaly(
    request: RULPredictionRequest,
    service: AnomalyDetectionService = Depends(get_anomaly_service),
) -> AnomalyDetectionResponse:
    """
    Detect anomalous machine behavior from current telemetry and cycle-to-cycle
    sensor deltas (46 canonical features) using the Day 5 Isolation Forest model.
    """
    try:
        return service.detect(request)
    except AnomalyModelUnavailableError as e:
        logger.warning("Anomaly detection requested but model is unavailable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Anomaly detection model is currently unavailable.",
        )
    except InvalidAnomalyScoreError as e:
        logger.error("Invalid anomaly score computation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while calculating the anomaly score.",
        )
    except Exception as e:
        logger.error("Unexpected anomaly detection failure: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during anomaly detection.",
        )

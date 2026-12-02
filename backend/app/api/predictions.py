import logging
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.repositories.machine_repository import DatabaseUnavailableError
from app.repositories.prediction_history_repository import (
    PredictionHistoryRepository,
    PredictionHistoryRepositoryError,
    get_prediction_history_repository,
)
from app.schemas.explanation import PredictionExplanationResponse
from app.schemas.prediction import (
    RULPredictionRequest,
    RULPredictionResponse,
)
from app.schemas.prediction_history import PredictionHistoryListResponse
from app.services.explanation_service import (
    ExplanationComputationError,
    ExplanationUnavailableError,
    InvalidFeatureSnapshotError,
    SHAPExplanationService,
)
from app.services.inference_service import (
    InvalidPredictionError,
    ModelUnavailableError,
    RULInferenceService,
    get_default_model_path,
)
from app.services.prediction_history_service import (
    PredictionHistoryService,
    get_prediction_history_service,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/predictions",
    tags=["Predictions"],
)

# Shared default service instance (lazy loading, configured with default artifact if available)
_default_inference_service = RULInferenceService(
    model_artifact_path=get_default_model_path()
)

# Shared default explanation service instance (lazy TreeExplainer caching)
_default_explanation_service = SHAPExplanationService(
    inference_service=_default_inference_service
)


def get_inference_service() -> RULInferenceService:
    """Dependency provider returning the active RULInferenceService instance."""
    return _default_inference_service


def get_explanation_service() -> SHAPExplanationService:
    """Dependency provider returning the active SHAPExplanationService instance."""
    return _default_explanation_service


@router.post(
    "/rul",
    response_model=RULPredictionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "RUL prediction successfully computed and persisted."},
        422: {"description": "Validation Error (invalid or missing request features)."},
        500: {"description": "Internal error during prediction computation."},
        503: {"description": "Trained RUL model or database is currently unavailable."},
    },
)
def predict_rul(
    request: RULPredictionRequest,
    service: RULInferenceService = Depends(get_inference_service),
    history_service: PredictionHistoryService = Depends(
        get_prediction_history_service
    ),
) -> RULPredictionResponse:
    """
    Predict Remaining Useful Life (RUL) in cycles for a machine given its current
    telemetry and cycle-to-cycle sensor deltas (46 canonical features), and persist
    the prediction result to the database.
    """
    try:
        response = service.predict(request)
    except ModelUnavailableError as e:
        logger.warning("RUL prediction requested but model is unavailable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RUL prediction model is currently unavailable.",
        )
    except InvalidPredictionError as e:
        logger.error("Invalid prediction computation: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while calculating the RUL prediction.",
        )
    except Exception as e:
        logger.error("Unexpected prediction failure: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected internal error occurred during prediction.",
        )

    try:
        history_service.record_prediction(request, response)
    except DatabaseUnavailableError as e:
        logger.error("Prediction computed but database persistence failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction could not be persisted because the database is unavailable.",
        )
    except PredictionHistoryRepositoryError as e:
        logger.error("Prediction persistence repository error: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction could not be persisted due to a database error.",
        )

    return response


@router.get(
    "/history",
    response_model=PredictionHistoryListResponse,
    status_code=status.HTTP_200_OK,
    responses={
        503: {"description": "Database service unavailable."},
    },
)
def get_prediction_history(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    history_service: PredictionHistoryService = Depends(
        get_prediction_history_service
    ),
) -> PredictionHistoryListResponse:
    """Retrieve paginated RUL prediction history ordered newest-first."""
    try:
        return history_service.get_history(skip=skip, limit=limit)
    except DatabaseUnavailableError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )


@router.get(
    "/{prediction_id}/explanation",
    response_model=PredictionExplanationResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Local SHAP explanation computed and verified."},
        404: {"description": "Prediction record not found."},
        422: {"description": "Saved feature snapshot is missing or violates the 46-feature contract."},
        500: {"description": "SHAP computation or additivity check failed."},
        503: {"description": "Model, SHAP explainer, or database is unavailable."},
    },
)
def explain_prediction(
    prediction_id: int,
    history_repo: PredictionHistoryRepository = Depends(
        get_prediction_history_repository
    ),
    explanation_service: SHAPExplanationService = Depends(get_explanation_service),
) -> PredictionExplanationResponse:
    """
    Compute a local SHAP explanation for an existing persisted RUL prediction.
    """
    try:
        prediction = history_repo.get_by_id(prediction_id)
    except DatabaseUnavailableError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction '{prediction_id}' not found.",
        )

    try:
        return explanation_service.explain_prediction(prediction)
    except InvalidFeatureSnapshotError as e:
        logger.warning(
            "Invalid feature_snapshot for prediction %s: %s", prediction_id, e
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(e),
        )
    except ExplanationUnavailableError as e:
        logger.warning(
            "SHAP explanation unavailable for prediction %s: %s", prediction_id, e
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SHAP explanation service is currently unavailable for this prediction.",
        )
    except ExplanationComputationError as e:
        logger.error(
            "SHAP explanation computation error for prediction %s: %s", prediction_id, e
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute verified SHAP explanation for this prediction.",
        )

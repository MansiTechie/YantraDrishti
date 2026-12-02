import logging
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.predictions import get_explanation_service
from app.schemas.explanation import GlobalFeatureImportanceResponse
from app.services.explanation_service import (
    GlobalImportanceUnavailableError,
    SHAPExplanationService,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/explanations",
    tags=["Explanations"],
)


@router.get(
    "/feature-importance",
    response_model=GlobalFeatureImportanceResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Verified global SHAP feature importance."},
        503: {"description": "Global SHAP feature importance artifact is not yet available."},
    },
)
def get_global_feature_importance(
    explanation_service: SHAPExplanationService = Depends(get_explanation_service),
) -> GlobalFeatureImportanceResponse:
    """
    Returns the verified global SHAP feature importance ranking across all 46 features.
    Returns HTTP 503 if the verified Day 6 ML artifact is not yet available.
    """
    try:
        return explanation_service.get_global_feature_importance()
    except GlobalImportanceUnavailableError as e:
        logger.warning("Global SHAP feature importance unavailable: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Global SHAP feature importance is not yet available.",
        )

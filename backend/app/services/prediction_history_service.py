from fastapi import Depends

from app.models.prediction_history import PredictionHistoryModel
from app.repositories.machine_repository import (
    MachineNotFoundError,
    MachineRepository,
    get_machine_repository,
)
from app.repositories.prediction_history_repository import (
    PredictionHistoryRepository,
    get_prediction_history_repository,
)
from app.schemas.prediction import RULPredictionRequest, RULPredictionResponse
from app.schemas.prediction_history import (
    PredictionHistoryListResponse,
    PredictionHistoryRecord,
)
from app.services.feature_service import extract_feature_dict


class PredictionHistoryService:
    """
    Service layer for persisting RUL predictions and retrieving prediction history.
    Validates machine associations against registered machines without inventing
    unregistered machine records.
    """

    def __init__(
        self,
        history_repo: PredictionHistoryRepository,
        machine_repo: MachineRepository,
    ):
        self.history_repo = history_repo
        self.machine_repo = machine_repo

    def record_prediction(
        self,
        request: RULPredictionRequest,
        response: RULPredictionResponse,
        include_feature_snapshot: bool = True,
    ) -> PredictionHistoryModel:
        """
        Persists a validated prediction result.
        Links machine_id and engine_id only if the machine is registered in the
        machines table; otherwise stores machine_id=None and engine_id=None.
        """
        machine = self.machine_repo.get_by_id(request.machine_id)
        verified_machine_id = machine.machine_id if machine is not None else None
        engine_id = machine.engine_id if machine is not None else None

        snapshot = extract_feature_dict(request) if include_feature_snapshot else None

        return self.history_repo.create(
            machine_id=verified_machine_id,
            engine_id=engine_id,
            predicted_rul_cycles=response.predicted_rul_cycles,
            unit=response.unit,
            model_name=response.model_name,
            model_version=response.model_version,
            cycle=request.cycle,
            feature_snapshot=snapshot,
        )

    def get_history(
        self, skip: int = 0, limit: int = 50
    ) -> PredictionHistoryListResponse:
        """Retrieves paginated prediction history across all predictions."""
        items, total = self.history_repo.get_all(skip=skip, limit=limit)
        return PredictionHistoryListResponse(
            items=[PredictionHistoryRecord.model_validate(item) for item in items],
            total=total,
            skip=skip,
            limit=limit,
        )

    def get_machine_history(
        self, machine_id: str, skip: int = 0, limit: int = 50
    ) -> PredictionHistoryListResponse:
        """
        Retrieves paginated prediction history for a specific registered machine.
        Raises MachineNotFoundError if machine_id does not exist in machines table.
        """
        machine = self.machine_repo.get_by_id(machine_id)
        if machine is None:
            raise MachineNotFoundError(f"Machine '{machine_id}' not found")

        items, total = self.history_repo.get_by_machine_id(
            machine_id=machine_id, skip=skip, limit=limit
        )
        return PredictionHistoryListResponse(
            items=[PredictionHistoryRecord.model_validate(item) for item in items],
            total=total,
            skip=skip,
            limit=limit,
        )


def get_prediction_history_service(
    history_repo: PredictionHistoryRepository = Depends(
        get_prediction_history_repository
    ),
    machine_repo: MachineRepository = Depends(get_machine_repository),
) -> PredictionHistoryService:
    """FastAPI dependency returning a PredictionHistoryService."""
    return PredictionHistoryService(
        history_repo=history_repo,
        machine_repo=machine_repo,
    )

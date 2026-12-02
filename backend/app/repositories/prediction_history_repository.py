import logging
from typing import Any, Optional

from fastapi import Depends
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.prediction_history import PredictionHistoryModel
from app.repositories.machine_repository import DatabaseUnavailableError

logger = logging.getLogger(__name__)


class PredictionHistoryRepositoryError(Exception):
    """Base exception for prediction history repository operations."""
    pass


class PredictionHistoryRepository:
    """
    Repository layer for PredictionHistoryModel database operations.
    Handles saving, paginated retrieval, and machine-wise history queries.
    """

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        *,
        predicted_rul_cycles: float,
        model_name: str,
        model_version: str,
        unit: str = "cycles",
        machine_id: Optional[str] = None,
        engine_id: Optional[int] = None,
        cycle: Optional[int] = None,
        feature_snapshot: Optional[dict[str, Any]] = None,
    ) -> PredictionHistoryModel:
        """Persists a new PredictionHistoryModel record to the database."""
        record = PredictionHistoryModel(
            machine_id=machine_id,
            engine_id=engine_id,
            predicted_rul_cycles=predicted_rul_cycles,
            unit=unit,
            model_name=model_name,
            model_version=model_version,
            cycle=cycle,
            feature_snapshot=feature_snapshot,
        )
        try:
            self.db.add(record)
            self.db.commit()
            self.db.refresh(record)
            return record
        except OperationalError as exc:
            self.db.rollback()
            logger.error("Database connection failure in prediction history create: %s", exc)
            raise DatabaseUnavailableError(
                "Database connection failed while persisting prediction history."
            ) from exc
        except IntegrityError as exc:
            self.db.rollback()
            logger.error("Integrity error in prediction history create: %s", exc)
            raise PredictionHistoryRepositoryError(
                "Failed to persist prediction history due to data integrity constraint."
            ) from exc
        except Exception:
            self.db.rollback()
            raise

    def get_by_id(self, prediction_id: int) -> Optional[PredictionHistoryModel]:
        """Retrieves a single prediction history record by primary key ID."""
        try:
            stmt = select(PredictionHistoryModel).where(
                PredictionHistoryModel.id == prediction_id
            )
            return self.db.scalars(stmt).first()
        except OperationalError as exc:
            logger.error(
                "Database connection failure in prediction history get_by_id: %s",
                exc,
            )
            raise DatabaseUnavailableError(
                "Database connection failed while retrieving prediction record."
            ) from exc

    def get_all(
        self, skip: int = 0, limit: int = 50
    ) -> tuple[list[PredictionHistoryModel], int]:
        """Retrieves paginated prediction history ordered newest-first."""
        try:
            total_stmt = select(func.count()).select_from(PredictionHistoryModel)
            total = self.db.scalar(total_stmt) or 0

            stmt = (
                select(PredictionHistoryModel)
                .order_by(
                    PredictionHistoryModel.created_at.desc(),
                    PredictionHistoryModel.id.desc(),
                )
                .offset(skip)
                .limit(limit)
            )
            items = list(self.db.scalars(stmt).all())
            return items, int(total)
        except OperationalError as exc:
            logger.error("Database connection failure in prediction history get_all: %s", exc)
            raise DatabaseUnavailableError(
                "Database connection failed while retrieving prediction history."
            ) from exc

    def get_by_machine_id(
        self, machine_id: str, skip: int = 0, limit: int = 50
    ) -> tuple[list[PredictionHistoryModel], int]:
        """Retrieves paginated prediction history for a specific machine ordered newest-first."""
        try:
            total_stmt = (
                select(func.count())
                .select_from(PredictionHistoryModel)
                .where(PredictionHistoryModel.machine_id == machine_id)
            )
            total = self.db.scalar(total_stmt) or 0

            stmt = (
                select(PredictionHistoryModel)
                .where(PredictionHistoryModel.machine_id == machine_id)
                .order_by(
                    PredictionHistoryModel.created_at.desc(),
                    PredictionHistoryModel.id.desc(),
                )
                .offset(skip)
                .limit(limit)
            )
            items = list(self.db.scalars(stmt).all())
            return items, int(total)
        except OperationalError as exc:
            logger.error(
                "Database connection failure in prediction history get_by_machine_id: %s",
                exc,
            )
            raise DatabaseUnavailableError(
                "Database connection failed while retrieving machine prediction history."
            ) from exc


def get_prediction_history_repository(
    db: Session = Depends(get_db),
) -> PredictionHistoryRepository:
    """FastAPI dependency returning a PredictionHistoryRepository."""
    return PredictionHistoryRepository(db)

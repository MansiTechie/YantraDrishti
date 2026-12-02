from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    func,
)

from app.db.base import Base


class PredictionHistoryModel(Base):
    """
    SQLAlchemy ORM Model representing persisted RUL prediction history.
    Optionally links to a registered machine via foreign key without inventing
    associations for unregistered machine IDs.
    """

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Optional foreign key to registered machine in 'machines' table
    machine_id = Column(
        String(128),
        ForeignKey("machines.machine_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    engine_id = Column(Integer, nullable=True, index=True)

    # Prediction output metadata
    predicted_rul_cycles = Column(Float, nullable=False)
    unit = Column(String(32), nullable=False, default="cycles")
    model_name = Column(String(128), nullable=False)
    model_version = Column(String(64), nullable=False)

    # Input context
    cycle = Column(Integer, nullable=True)
    feature_snapshot = Column(JSON, nullable=True)

    # Creation timestamp
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

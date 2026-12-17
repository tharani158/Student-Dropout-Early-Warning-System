"""SQLAlchemy 2.x ORM models for EduGuard Member 3 PostgreSQL persistence."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ml.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version_tag: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    prediction_timeframe: Mapped[str] = mapped_column(String(64), nullable=False, default="End of Year 1")
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    cv_roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    random_seed: Mapped[int] = mapped_column(Integer, nullable=False, default=42)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    evaluations: Mapped[list["EvaluationResult"]] = relationship(
        back_populates="model_version",
        cascade="all, delete-orphan",
        order_by="EvaluationResult.evaluated_at.desc()",
    )
    predictions: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="model_version",
    )

    __table_args__ = (
        Index("ix_model_versions_name_active", "model_name", "is_active"),
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("model_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision_dropout: Mapped[float] = mapped_column(Float, nullable=False)
    recall_dropout: Mapped[float] = mapped_column(Float, nullable=False)
    specificity: Mapped[float] = mapped_column(Float, nullable=False)
    f1_dropout: Mapped[float] = mapped_column(Float, nullable=False)
    f1_macro: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=False)
    tn: Mapped[int] = mapped_column(Integer, nullable=False)
    fp: Mapped[int] = mapped_column(Integer, nullable=False)
    fn: Mapped[int] = mapped_column(Integer, nullable=False)
    tp: Mapped[int] = mapped_column(Integer, nullable=False)
    class_wise_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    model_version: Mapped["ModelVersion"] = relationship(back_populates="evaluations")


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    model_version_tag: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    input_features: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(16), nullable=False)
    dropout_probability: Mapped[float] = mapped_column(Float, nullable=False)
    graduate_probability: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    prediction_timeframe: Mapped[str] = mapped_column(String(64), nullable=False, default="End of Year 1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)

    model_version: Mapped["ModelVersion | None"] = relationship(back_populates="predictions")

    __table_args__ = (
        CheckConstraint("predicted_class IN (0, 1)", name="ck_prediction_class_binary"),
        CheckConstraint("dropout_probability >= 0.0 AND dropout_probability <= 1.0", name="ck_dropout_prob_range"),
        CheckConstraint("graduate_probability >= 0.0 AND graduate_probability <= 1.0", name="ck_graduate_prob_range"),
        CheckConstraint("risk_level IN ('Low Risk', 'Medium Risk', 'High Risk')", name="ck_risk_level_valid"),
    )

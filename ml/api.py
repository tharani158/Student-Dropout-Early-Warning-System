"""FastAPI router for Member 3 ML Prediction, History, Model Versioning, Evaluation, and Training."""
from __future__ import annotations

import json
import os
import secrets
import threading
from datetime import datetime, timezone
from typing import Any, Literal, Union

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ml.db import DatabaseError, check_db_connection, get_db
from ml.db_service import (
    get_active_evaluations,
    get_active_model_version,
    get_prediction_by_id,
    list_model_versions,
    list_predictions,
    save_prediction_record,
)
from ml.evaluate import DEFAULT_RESULTS_DIR, evaluate_models
from ml.predict import MODEL_ALIASES, clear_model_cache, predict_student_dropout
from ml.train_models import DEFAULT_MODELS_DIR, train_all_models

router = APIRouter(prefix="/api/ml", tags=["ML Prediction & Evaluation"])

ALLOWED_PLOTS = {
    "roc_curves.png",
    "precision_recall_curves.png",
    "confusion_matrices.png",
    "model_comparison.png",
}

_training_lock = threading.Lock()
_training_state: dict[str, Any] = {
    "status": "idle",
    "started_at": None,
    "completed_at": None,
    "error": None,
    "generated_versions": {},
}


class StudentPredictionRequest(BaseModel):
    model_name: str = Field(default="logistic_regression", description="Model to use: 'logistic_regression' or 'knn'")
    age: float = Field(..., ge=15.0, le=100.0, description="Age at enrollment (years)")
    gender: Union[int, str] = Field(..., description="Gender code (UCI: 0=female, 1=male)")
    scholarship: Union[int, str] = Field(..., description="Scholarship holder (0 or 1)")
    parental_education: Union[int, str] = Field(..., description="Parental qualification code (UCI: 1-44)")
    overall_academic_score: float = Field(..., ge=0.0, le=20.0, description="Mean of 1st & 2nd sem grades (0-20)")
    latest_semester_score: float = Field(..., ge=0.0, le=20.0, description="2nd semester grade (0-20)")
    score_trend: float = Field(..., ge=-20.0, le=20.0, description="2nd sem minus 1st sem grade")
    engagement_rate: float | None = Field(default=None, ge=0.0, le=1.0, description="2nd sem evaluation participation proxy (0-1)")
    financial_stress_flag: Union[int, str] = Field(..., description="Financial stress flag (0 or 1)")


class StudentPredictionResponse(BaseModel):
    prediction_id: int
    model_used: str
    model_version: str
    predicted_class: int
    predicted_label: str
    dropout_probability: float
    graduate_probability: float
    risk_level: str
    prediction_timeframe: str = "End of Year 1"
    created_at: str


def _db_session_dep():
    try:
        yield from get_db()
    except DatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/models")
def get_ml_models(db: Session = Depends(_db_session_dep)) -> dict[str, Any]:
    """Return available Member 3 models, active versions, and full version history from PostgreSQL."""
    meta_path = DEFAULT_MODELS_DIR / "training_metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        all_versions = list_model_versions(db)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Could not query model_versions from PostgreSQL.") from exc

    models_status = {}
    for key in ("logistic_regression", "knn"):
        filename = MODEL_ALIASES[key]
        artifact_path = DEFAULT_MODELS_DIR / filename
        active_mv = get_active_model_version(db, key)
        model_meta = metadata.get("models", {}).get(key, {})
        models_status[key] = {
            "available": artifact_path.is_file(),
            "artifact": filename,
            "active_version": active_mv.version_tag if active_mv else model_meta.get("version_tag"),
            "best_params": active_mv.hyperparameters if active_mv else model_meta.get("best_params"),
            "best_cv_roc_auc": active_mv.cv_roc_auc if active_mv else model_meta.get("best_cv_roc_auc"),
            "cv_folds": model_meta.get("cv_folds", 5),
        }

    version_history = [
        {
            "id": mv.id,
            "version_tag": mv.version_tag,
            "model_name": mv.model_name,
            "is_active": mv.is_active,
            "cv_roc_auc": mv.cv_roc_auc,
            "hyperparameters": mv.hyperparameters,
            "train_rows": mv.train_rows,
            "random_seed": mv.random_seed,
            "artifact_path": mv.artifact_path,
            "created_at": mv.created_at.isoformat(),
        }
        for mv in all_versions
    ]

    return {
        "prediction_timeframe": metadata.get("prediction_timeframe", "End of Year 1"),
        "dataset": metadata.get("dataset", "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)"),
        "input_features": metadata.get("input_features", []),
        "models": models_status,
        "versions": version_history,
        "database_persistence": True,
        "database_connected": check_db_connection()["connected"],
    }


@router.get("/metrics")
def get_ml_metrics(db: Session = Depends(_db_session_dep)) -> dict[str, Any]:
    """Return persisted evaluation metrics from PostgreSQL (or JSON fallback) and plot URLs."""
    source = "postgresql"
    try:
        metrics = get_active_evaluations(db)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Could not query evaluation_results from PostgreSQL.") from exc

    if not metrics:
        metrics_path = DEFAULT_RESULTS_DIR / "evaluation_metrics.json"
        if not metrics_path.is_file():
            raise HTTPException(status_code=503, detail="Evaluation metrics not found. Run `python -m ml.evaluate` first.")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        source = "json_fallback"

    meta_path = DEFAULT_MODELS_DIR / "training_metadata.json"
    training_metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    kaggle_path = DEFAULT_RESULTS_DIR / "kaggle_secondary_metrics.json"
    kaggle_secondary = json.loads(kaggle_path.read_text(encoding="utf-8")) if kaggle_path.is_file() else None

    plots = {
        name.replace(".png", ""): f"/api/ml/plots/{name}"
        for name in sorted(ALLOWED_PLOTS)
        if (DEFAULT_RESULTS_DIR / name).is_file()
    }

    return {
        "source": source,
        "prediction_timeframe": "End of Year 1",
        "primary_dataset": "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)",
        "metrics": metrics,
        "training_metadata": {
            "random_seed": training_metadata.get("random_seed"),
            "train_rows": training_metadata.get("train_rows"),
            "logistic_regression_best_params": training_metadata.get("models", {}).get("logistic_regression", {}).get("best_params"),
            "logistic_regression_cv_roc_auc": training_metadata.get("models", {}).get("logistic_regression", {}).get("best_cv_roc_auc"),
            "knn_best_params": training_metadata.get("models", {}).get("knn", {}).get("best_params"),
            "knn_cv_roc_auc": training_metadata.get("models", {}).get("knn", {}).get("best_cv_roc_auc"),
        },
        "kaggle_secondary": kaggle_secondary,
        "plots": plots,
    }


@router.post("/predict", response_model=StudentPredictionResponse)
def predict_dropout(
    payload: StudentPredictionRequest,
    db: Session = Depends(_db_session_dep),
) -> StudentPredictionResponse:
    """Predict student dropout outcome, probability, and risk level, and persist to PostgreSQL."""
    record = payload.model_dump(exclude={"model_name"})
    key = payload.model_name.strip().lower()
    canonical = "logistic_regression" if key in {"lr", "logistic_regression"} else ("knn" if key == "knn" else None)

    active_mv = None
    if canonical is not None:
        try:
            active_mv = get_active_model_version(db, canonical)
        except SQLAlchemyError as exc:
            raise HTTPException(status_code=503, detail="Database error resolving active model version.") from exc

    try:
        result = predict_student_dropout(
            record,
            model_name=payload.model_name,
            model_version=active_mv.version_tag if active_mv else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    try:
        saved = save_prediction_record(
            db,
            input_features=record,
            prediction=result,
            model_version_id=active_mv.id if active_mv else None,
        )
    except SQLAlchemyError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Failed to persist prediction record to PostgreSQL.") from exc

    return StudentPredictionResponse(
        prediction_id=saved.id,
        model_used=saved.model_name,
        model_version=saved.model_version_tag,
        predicted_class=saved.predicted_class,
        predicted_label=saved.predicted_label,
        dropout_probability=saved.dropout_probability,
        graduate_probability=saved.graduate_probability,
        risk_level=saved.risk_level,
        prediction_timeframe=saved.prediction_timeframe,
        created_at=saved.created_at.isoformat(),
    )


@router.get("/predictions")
def get_prediction_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    model_name: Literal["logistic_regression", "knn"] | None = Query(default=None),
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"] | None = Query(default=None),
    db: Session = Depends(_db_session_dep),
) -> dict[str, Any]:
    """Return paginated prediction history from PostgreSQL with optional model and risk filters."""
    try:
        total, rows = list_predictions(
            db,
            limit=limit,
            offset=offset,
            model_name=model_name,
            risk_level=risk_level,
        )
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Failed to query prediction_records from PostgreSQL.") from exc

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "records": [
            {
                "id": r.id,
                "model_name": r.model_name,
                "model_version": r.model_version_tag,
                "predicted_class": r.predicted_class,
                "predicted_label": r.predicted_label,
                "dropout_probability": r.dropout_probability,
                "graduate_probability": r.graduate_probability,
                "risk_level": r.risk_level,
                "prediction_timeframe": r.prediction_timeframe,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/predictions/{prediction_id}")
def get_prediction_detail(
    prediction_id: int,
    db: Session = Depends(_db_session_dep),
) -> dict[str, Any]:
    """Return an individual prediction record by ID from PostgreSQL."""
    if prediction_id < 1:
        raise HTTPException(status_code=422, detail="prediction_id must be a positive integer.")
    try:
        row = get_prediction_by_id(db, prediction_id)
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Failed to query prediction_records from PostgreSQL.") from exc

    if row is None:
        raise HTTPException(status_code=404, detail=f"Prediction record {prediction_id} not found.")

    return {
        "id": row.id,
        "model_version_id": row.model_version_id,
        "model_name": row.model_name,
        "model_version": row.model_version_tag,
        "input_features": row.input_features,
        "predicted_class": row.predicted_class,
        "predicted_label": row.predicted_label,
        "dropout_probability": row.dropout_probability,
        "graduate_probability": row.graduate_probability,
        "risk_level": row.risk_level,
        "prediction_timeframe": row.prediction_timeframe,
        "created_at": row.created_at.isoformat(),
    }


def _run_training_job() -> None:
    """Execute model retraining + evaluation safely under _training_lock."""
    try:
        meta = train_all_models(persist_to_db=True)
        evaluate_models(persist_to_db=True)
        clear_model_cache()
        _training_state.update({
            "status": "completed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
            "generated_versions": {
                "logistic_regression": meta["models"]["logistic_regression"]["version_tag"],
                "knn": meta["models"]["knn"]["version_tag"],
            },
        })
    except Exception as exc:
        _training_state.update({
            "status": "failed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        if _training_lock.locked():
            _training_lock.release()


@router.post("/train", status_code=202)
def trigger_model_training(
    background_tasks: BackgroundTasks,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> dict[str, Any]:
    """Trigger a controlled background retraining job with concurrency lock and optional admin token."""
    configured_token = (os.environ.get("ML_ADMIN_TOKEN") or "").strip()
    if configured_token:
        if not x_admin_token or not secrets.compare_digest(x_admin_token, configured_token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token.")

    acquired = _training_lock.acquire(blocking=False)
    if not acquired:
        raise HTTPException(status_code=409, detail="A model training job is already running.")

    try:
        _training_state.update({
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "error": None,
            "generated_versions": {},
        })
        background_tasks.add_task(_run_training_job)
    except Exception:
        if _training_lock.locked():
            _training_lock.release()
        raise

    return {
        "status": "running",
        "message": "Controlled model training job started in background.",
        "started_at": _training_state["started_at"],
    }


@router.get("/train/status")
def get_training_status() -> dict[str, Any]:
    """Return the current status of the controlled model training job."""
    return dict(_training_state)


@router.get("/plots/{filename}")
def get_ml_plot(filename: str) -> FileResponse:
    """Serve saved evaluation plot PNGs safely."""
    if filename not in ALLOWED_PLOTS:
        raise HTTPException(status_code=404, detail="Plot not found.")
    path = (DEFAULT_RESULTS_DIR / filename).resolve()
    if path.parent != DEFAULT_RESULTS_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(path, media_type="image/png", filename=filename)

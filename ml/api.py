"""FastAPI router for Member 3 ML Prediction, Model Info, and Evaluation Metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Union

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ml.evaluate import DEFAULT_RESULTS_DIR
from ml.predict import MODEL_ALIASES, predict_student_dropout
from ml.train_models import DEFAULT_MODELS_DIR

router = APIRouter(prefix="/api/ml", tags=["ML Prediction & Evaluation"])

ALLOWED_PLOTS = {
    "roc_curves.png",
    "precision_recall_curves.png",
    "confusion_matrices.png",
    "model_comparison.png",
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
    model_used: str
    predicted_class: int
    predicted_label: str
    dropout_probability: float
    graduate_probability: float
    prediction_timeframe: str = "End of Year 1"


@router.get("/models")
def get_ml_models() -> dict[str, Any]:
    """Return available Member 3 models, artifact status, and tuned hyperparameters."""
    meta_path = DEFAULT_MODELS_DIR / "training_metadata.json"
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    models_status = {}
    for key in ("logistic_regression", "knn"):
        filename = MODEL_ALIASES[key]
        artifact_path = DEFAULT_MODELS_DIR / filename
        model_meta = metadata.get("models", {}).get(key, {})
        models_status[key] = {
            "available": artifact_path.is_file(),
            "artifact": filename,
            "best_params": model_meta.get("best_params"),
            "best_cv_roc_auc": model_meta.get("best_cv_roc_auc"),
            "cv_folds": model_meta.get("cv_folds"),
        }

    return {
        "prediction_timeframe": metadata.get("prediction_timeframe", "End of Year 1"),
        "dataset": metadata.get("dataset", "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)"),
        "input_features": metadata.get("input_features", []),
        "models": models_status,
        "database_persistence": False,
        "prediction_history_note": "No database is configured in this repository; predictions are stateless.",
    }


@router.get("/metrics")
def get_ml_metrics() -> dict[str, Any]:
    """Return actual held-out evaluation metrics, confusion matrices, and plot URLs."""
    metrics_path = DEFAULT_RESULTS_DIR / "evaluation_metrics.json"
    if not metrics_path.is_file():
        raise HTTPException(status_code=503, detail="Evaluation metrics not found. Run `python -m ml.evaluate` first.")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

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
def predict_dropout(payload: StudentPredictionRequest) -> StudentPredictionResponse:
    """Predict student dropout outcome and probability using the selected saved pipeline."""
    record = payload.model_dump(exclude={"model_name"})
    try:
        result = predict_student_dropout(record, model_name=payload.model_name)
        return StudentPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@router.get("/plots/{filename}")
def get_ml_plot(filename: str) -> FileResponse:
    """Serve saved evaluation plot PNGs safely."""
    if filename not in ALLOWED_PLOTS:
        raise HTTPException(status_code=404, detail="Plot not found.")
    path = (DEFAULT_RESULTS_DIR / filename).resolve()
    if path.parent != DEFAULT_RESULTS_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(path, media_type="image/png", filename=filename)

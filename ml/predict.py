"""Phase 7: Prediction Module for EduGuard End-of-Year-1 Models."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.data_prep import BASE_DIR, CATEGORICAL_FEATURES, INDICATOR_FEATURES, NUMERIC_FEATURES
from ml.train_models import DEFAULT_MODELS_DIR

RISK_THRESHOLDS_PATH = BASE_DIR / "config" / "risk_thresholds.json"

MODEL_ALIASES = {
    "logistic_regression": "logistic_regression_uci_binary.joblib",
    "lr": "logistic_regression_uci_binary.joblib",
    "knn": "knn_uci_binary.joblib",
}

REQUIRED_INPUT_FIELDS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_risk_thresholds(path: Path = RISK_THRESHOLDS_PATH) -> dict[str, Any]:
    """Load provisional risk-band thresholds coordinated with Member 4 labels."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "thresholds": {"low_risk_max_exclusive": 0.35, "medium_risk_max_exclusive": 0.65},
        "labels": {"low": "Low Risk", "medium": "Medium Risk", "high": "High Risk"},
    }


def classify_risk_level(dropout_probability: float, thresholds_path: Path = RISK_THRESHOLDS_PATH) -> str:
    """Map dropout probability in [0, 1] to provisional Low/Medium/High Risk bands."""
    if not isinstance(dropout_probability, (int, float)) or not math.isfinite(dropout_probability):
        raise ValueError(f"Dropout probability must be a finite number, got {dropout_probability!r}.")
    if dropout_probability < 0.0 or dropout_probability > 1.0:
        raise ValueError(f"Dropout probability must be between 0 and 1, got {dropout_probability!r}.")
    cfg = load_risk_thresholds(thresholds_path)
    low_max = float(cfg["thresholds"]["low_risk_max_exclusive"])
    med_max = float(cfg["thresholds"]["medium_risk_max_exclusive"])
    labels = cfg["labels"]
    if dropout_probability < low_max:
        return str(labels["low"])
    if dropout_probability < med_max:
        return str(labels["medium"])
    return str(labels["high"])


@lru_cache(maxsize=8)
def _load_cached_pipeline(resolved_path: str, mtime_ns: int):
    return joblib.load(resolved_path)


def clear_model_cache() -> None:
    """Clear in-process pipeline cache after retraining."""
    _load_cached_pipeline.cache_clear()


def load_model(model_name: str = "logistic_regression", models_dir: Path = DEFAULT_MODELS_DIR):
    """Load a saved complete sklearn Pipeline (preprocessor + classifier) with mtime-aware caching."""
    key = model_name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {sorted(MODEL_ALIASES.keys())}")
    model_path = (models_dir / MODEL_ALIASES[key]).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model pipeline not found at {model_path}. Run training first.")
    return _load_cached_pipeline(str(model_path), model_path.stat().st_mtime_ns)


def _resolve_active_version_tag(canonical_name: str, models_dir: Path) -> str:
    meta_path = models_dir / "training_metadata.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tag = meta.get("models", {}).get(canonical_name, {}).get("version_tag")
            if tag:
                return str(tag)
        except Exception:
            pass
    prefix = "lr-uci" if canonical_name == "logistic_regression" else "knn-uci"
    return f"{prefix}-v1.0.0"


def validate_student_record(record: dict[str, Any]) -> pd.DataFrame:
    """Validate and format a single student feature record for inference."""
    if not isinstance(record, dict) or not record:
        raise ValueError("Student feature record must be a non-empty dictionary.")

    missing_fields = [f for f in REQUIRED_INPUT_FIELDS if f not in record]
    if missing_fields:
        raise ValueError(f"Missing required student feature(s): {missing_fields}")

    cleaned: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        val = record[col]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            if col == "engagement_rate":
                cleaned[col] = float("nan")
                continue
            raise ValueError(f"Numeric field '{col}' cannot be null/NaN.")
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Numeric field '{col}' must be a valid number, got {val!r}.") from exc
        if not math.isfinite(num):
            raise ValueError(f"Numeric field '{col}' must be finite, got {val!r}.")
        cleaned[col] = num

    for col in CATEGORICAL_FEATURES:
        val = record[col]
        if val is None or str(val).strip() == "":
            raise ValueError(f"Categorical field '{col}' cannot be empty or null.")
        cleaned[col] = str(val).strip()

    if "engagement_rate__missing" in record:
        cleaned["engagement_rate__missing"] = int(bool(record["engagement_rate__missing"]))
    else:
        cleaned["engagement_rate__missing"] = 1 if math.isnan(cleaned["engagement_rate"]) else 0

    ordered_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + INDICATOR_FEATURES
    return pd.DataFrame([cleaned], columns=ordered_cols)


def predict_student_dropout(
    record: dict[str, Any],
    model_name: str = "logistic_regression",
    models_dir: Path = DEFAULT_MODELS_DIR,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Predict binary dropout outcome, probability, and provisional risk band using a fitted sklearn Pipeline."""
    pipeline = load_model(model_name=model_name, models_dir=models_dir)
    input_df = validate_student_record(record)

    proba = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.classes_)
    idx_0 = classes.index(0)
    idx_1 = classes.index(1)

    graduate_prob = float(proba[idx_0])
    dropout_prob = float(proba[idx_1])
    predicted_class = int(pipeline.predict(input_df)[0])
    canonical_name = "logistic_regression" if model_name.strip().lower() in {"lr", "logistic_regression"} else "knn"
    version_tag = model_version or _resolve_active_version_tag(canonical_name, models_dir)

    return {
        "model_used": canonical_name,
        "model_version": version_tag,
        "predicted_class": predicted_class,
        "predicted_label": "Dropout" if predicted_class == 1 else "Graduate",
        "dropout_probability": round(dropout_prob, 6),
        "graduate_probability": round(graduate_prob, 6),
        "risk_level": classify_risk_level(dropout_prob),
    }


"""Phase 7: Prediction Module for EduGuard End-of-Year-1 Models."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.data_prep import CATEGORICAL_FEATURES, INDICATOR_FEATURES, NUMERIC_FEATURES
from ml.train_models import DEFAULT_MODELS_DIR

MODEL_ALIASES = {
    "logistic_regression": "logistic_regression_uci_binary.joblib",
    "lr": "logistic_regression_uci_binary.joblib",
    "knn": "knn_uci_binary.joblib",
}

REQUIRED_INPUT_FIELDS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=4)
def _load_cached_pipeline(resolved_path: str):
    return joblib.load(resolved_path)


def load_model(model_name: str = "logistic_regression", models_dir: Path = DEFAULT_MODELS_DIR):
    """Load a saved complete sklearn Pipeline (preprocessor + classifier) with in-process caching."""
    key = model_name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"Unsupported model '{model_name}'. Choose from: {sorted(MODEL_ALIASES.keys())}")
    model_path = (models_dir / MODEL_ALIASES[key]).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model pipeline not found at {model_path}. Run training first.")
    return _load_cached_pipeline(str(model_path))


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
) -> dict[str, Any]:
    """Predict binary dropout outcome and probability using a fitted sklearn Pipeline."""
    pipeline = load_model(model_name=model_name, models_dir=models_dir)
    input_df = validate_student_record(record)

    proba = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.classes_)
    idx_0 = classes.index(0)
    idx_1 = classes.index(1)

    graduate_prob = float(proba[idx_0])
    dropout_prob = float(proba[idx_1])
    predicted_class = int(pipeline.predict(input_df)[0])

    return {
        "model_used": "logistic_regression" if model_name.strip().lower() in {"lr", "logistic_regression"} else "knn",
        "predicted_class": predicted_class,
        "predicted_label": "Dropout" if predicted_class == 1 else "Graduate",
        "dropout_probability": round(dropout_prob, 6),
        "graduate_probability": round(graduate_prob, 6),
    }


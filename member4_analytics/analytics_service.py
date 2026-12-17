"""Data access and analytics for the Student Dropout Early Warning project.

The service reads the existing Member 3/Member 2 CSV outputs. Clustering and
PCA use only the declared student features; outcomes and provenance are kept
for interpreting results, never used to fit the unsupervised models.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .risk import band


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(os.environ.get("MEMBER4_DATA_DIR", PROJECT_ROOT / "student_dropout_project_outputs"))
DATASET_FILE = "combined_student_dropout_dataset.csv"
PREDICTIONS_FILE = "student_risk_predictions.csv"
MODEL_METRICS_FILE = "model_comparison.csv"
CV_METRICS_FILE = "cross_validation_results.csv"
FEATURES = [
    "age", "gender", "scholarship", "academic_overall", "academic_recent",
    "academic_trend", "engagement_proxy",
]
CATEGORICAL_FEATURES = ["gender", "scholarship"]
NUMERIC_FEATURES = [name for name in FEATURES if name not in CATEGORICAL_FEATURES]
CATEGORY_LABELS = {
    "gender": {"0": "Female", "0.0": "Female", "female": "Female", "1": "Male", "1.0": "Male", "male": "Male"},
    "scholarship": {"0": "No", "0.0": "No", "no": "No", "1": "Yes", "1.0": "Yes", "yes": "Yes"},
}
MAX_CLUSTER_ROWS = 3000
MAX_PLOT_ROWS = 650
RANDOM_STATE = 42


class AnalyticsDataError(RuntimeError):
    """Raised when a required project output is missing or malformed."""


def _category_label(column: str, value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip()
    return CATEGORY_LABELS.get(column, {}).get(cleaned.casefold(), cleaned)


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = frame[FEATURES].copy()
    for name in CATEGORICAL_FEATURES:
        features[name] = features[name].map(lambda value: _category_label(name, value)).fillna("Missing")
    for name in NUMERIC_FEATURES:
        features[name] = pd.to_numeric(features[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return features


def _read_csv(filename: str, required: list[str] | None = None) -> pd.DataFrame:
    path = OUTPUT_DIR / filename
    if not path.is_file():
        raise AnalyticsDataError(f"Required project output not found: {path}")
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception as exc:  # pandas exposes several parser/encoding exceptions
        raise AnalyticsDataError(f"Could not read {filename}: {exc}") from exc
    missing = sorted(set(required or []) - set(frame.columns))
    if missing:
        raise AnalyticsDataError(f"{filename} is missing required column(s): {', '.join(missing)}")
    return frame


@lru_cache(maxsize=1)
def dataset() -> pd.DataFrame:
    return _read_csv(DATASET_FILE, FEATURES + ["target", "data_source"])


@lru_cache(maxsize=1)
def predictions() -> pd.DataFrame:
    return _read_csv(PREDICTIONS_FILE, FEATURES + ["dropout_probability", "risk_level"])


@lru_cache(maxsize=1)
def model_metrics() -> pd.DataFrame:
    return _read_csv(MODEL_METRICS_FILE, ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "PR AUC", "MCC"])


@lru_cache(maxsize=1)
def cv_metrics() -> pd.DataFrame:
    path = OUTPUT_DIR / CV_METRICS_FILE
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}


def summary() -> dict[str, Any]:
    frame = dataset()
    risk = predictions()
    target = pd.to_numeric(frame["target"], errors="coerce")
    metrics = model_metrics().sort_values("ROC AUC", ascending=False)
    missing = frame.isna().sum()
    duplicate_rows = int(frame.duplicated().sum())
    return {
        "record_count": int(len(frame)),
        "feature_count": int(len(FEATURES)),
        "features": FEATURES,
        "dropout_count": int(target.eq(1).sum()),
        "retained_count": int(target.eq(0).sum()),
        "dropout_rate": round(float(target.mean() * 100), 2),
        "class_distribution": _counts(target.map({0: "Retained", 1: "Dropout"}).fillna("Unknown")),
        "source_distribution": _counts(frame["data_source"].fillna("Unknown")),
        "risk_distribution": _counts(risk["risk_level"].fillna("Unknown")),
        "missing_values": {str(k): int(v) for k, v in missing.items()},
        "missing_cells": int(missing.sum()),
        "duplicate_rows": duplicate_rows,
        "best_model_by_roc_auc": str(metrics.iloc[0]["Model"]) if not metrics.empty else None,
        "best_roc_auc": round(float(metrics.iloc[0]["ROC AUC"]), 4) if not metrics.empty else None,
    }


def comparison() -> dict[str, Any]:
    frame = model_metrics().copy()
    cv = cv_metrics()
    rows = frame.replace({np.nan: None}).to_dict(orient="records")
    cv_rows = cv.replace({np.nan: None}).to_dict(orient="records") if not cv.empty else []
    return {"metrics": rows, "cross_validation": cv_rows, "metric_names": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "PR AUC", "MCC"]}


def quality() -> dict[str, Any]:
    frame = dataset()
    return {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "columns": [
            {"name": str(column), "dtype": str(frame[column].dtype),
             "missing": int(frame[column].isna().sum()),
             "missing_percent": round(float(frame[column].isna().mean() * 100), 2),
             "unique": int(frame[column].nunique(dropna=True))}
            for column in frame.columns
        ],
        "duplicate_rows": int(frame.duplicated().sum()),
        "missing_cells": int(frame.isna().sum().sum()),
    }


def _sample() -> pd.DataFrame:
    frame = dataset()
    return frame.sample(n=min(len(frame), MAX_CLUSTER_ROWS), random_state=RANDOM_STATE).reset_index(drop=True)


def _feature_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Impute and one-hot encode features without using labels or source."""
    raw = model_features(frame)
    raw[NUMERIC_FEATURES] = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(raw[NUMERIC_FEATURES])
    encoded = pd.get_dummies(raw, columns=CATEGORICAL_FEATURES, dtype=float)
    values = encoded.to_numpy(dtype=float)
    values = StandardScaler().fit_transform(values)
    return values, [str(column) for column in encoded.columns]


@lru_cache(maxsize=1)
def cluster_results() -> dict[str, Any]:
    frame = _sample()
    matrix, _ = _feature_matrix(frame)
    if len(frame) < 3:
        raise AnalyticsDataError("At least three usable records are required for clustering.")
    distinct = len(np.unique(matrix, axis=0))
    if distinct < 2:
        raise AnalyticsDataError("Clustering requires at least two distinct feature rows.")
    candidate_counts = range(2, min(6, distinct, len(frame) - 1) + 1)
    count_diagnostics = []
    for candidate_k in candidate_counts:
        candidate = KMeans(n_clusters=candidate_k, random_state=RANDOM_STATE, n_init=5)
        candidate_labels = candidate.fit_predict(matrix)
        if len(np.unique(candidate_labels)) < 2:
            continue
        count_diagnostics.append({
            "clusters": candidate_k,
            "inertia": round(float(candidate.inertia_), 3),
            "silhouette": silhouette(matrix, candidate_labels),
            "davies_bouldin": round(float(davies_bouldin_score(matrix, candidate_labels)), 4),
        })
    if not count_diagnostics:
        raise AnalyticsDataError("K-Means could not separate the sampled rows.")
    selected_k = max(count_diagnostics, key=lambda item: item["silhouette"])["clusters"]
    algorithms = {
        "K-Means": KMeans(n_clusters=selected_k, random_state=RANDOM_STATE, n_init=10),
        "Ward hierarchical": AgglomerativeClustering(n_clusters=selected_k, linkage="ward"),
        "Gaussian mixture": GaussianMixture(n_components=selected_k, random_state=RANDOM_STATE, n_init=3),
    }
    outcomes = pd.to_numeric(frame["target"], errors="coerce")
    results: dict[str, Any] = {
        "sample_size": int(len(frame)), "dataset_size": int(len(dataset())),
        "selected_cluster_count": int(selected_k), "cluster_count_diagnostics": count_diagnostics,
        "selection_method": "Highest sampled silhouette among K-Means candidates; inertia and Davies-Bouldin are reported for review.",
        "algorithms": {},
    }
    for name, estimator in algorithms.items():
        labels = estimator.fit_predict(matrix)
        valid_outcomes = outcomes.isin([0, 1])
        diagnostics = {
            "silhouette": silhouette(matrix, labels),
            "davies_bouldin": round(float(davies_bouldin_score(matrix, labels)), 4) if len(np.unique(labels)) > 1 else None,
            "adjusted_rand_vs_target": round(float(adjusted_rand_score(outcomes[valid_outcomes], labels[valid_outcomes])), 4) if valid_outcomes.sum() >= 2 else None,
        }
        clusters = []
        for label in sorted(np.unique(labels)):
            selected = labels == label
            rows = frame.loc[selected]
            dropouts = outcomes[selected & valid_outcomes]
            clusters.append({
                "cluster": int(label),
                "records": int(selected.sum()),
                "known_outcomes": int(len(dropouts)),
                "dropout_rate": finite_round(dropouts.mean() * 100, 2),
                "mean_academic_overall": finite_round(pd.to_numeric(rows["academic_overall"], errors="coerce").mean(), 3),
                "mean_engagement": finite_round(pd.to_numeric(rows["engagement_proxy"], errors="coerce").mean(), 3),
                "sources": _counts(rows["data_source"].fillna("Unknown")),
            })
        results["algorithms"][name] = {"diagnostics": diagnostics, "clusters": clusters}
    return results


def finite_round(value: float, decimals: int) -> float | None:
    return round(float(value), decimals) if np.isfinite(value) else None


def silhouette(matrix: np.ndarray, labels: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2:
        return None
    try:
        return round(float(silhouette_score(matrix, labels, sample_size=min(1000, len(labels)), random_state=RANDOM_STATE)), 4)
    except ValueError:
        return round(float(silhouette_score(matrix, labels)), 4)


@lru_cache(maxsize=1)
def pca_result() -> dict[str, Any]:
    frame = _sample()
    matrix, _ = _feature_matrix(frame)
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise AnalyticsDataError("At least two rows and two encoded features are required for PCA.")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    scores = pca.fit_transform(matrix)
    points = pd.DataFrame({
        "pc1": scores[:, 0], "pc2": scores[:, 1],
        "target": pd.to_numeric(frame["target"], errors="coerce").where(lambda values: values.isin([0, 1])),
        "source": frame["data_source"].fillna("Unknown").astype(str),
    })
    if len(points) > MAX_PLOT_ROWS:
        points = points.sample(n=MAX_PLOT_ROWS, random_state=RANDOM_STATE)
    return {
        "sample_size": int(len(frame)),
        "plot_size": int(len(points)),
        "explained_variance_ratio": [finite_round(v, 4) for v in pca.explained_variance_ratio_],
        "points": points.round(4).replace({np.nan: None}).to_dict(orient="records"),
    }


def load_model(path: Path):
    import joblib

    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact["pipeline"], artifact.get("risk_policy")
    return artifact, None


def tree_inputs(model, frame: pd.DataFrame):
    if hasattr(model, "steps"):
        return model.steps[-1][1], model[:-1].transform(frame)
    return model, frame


def feature_importance() -> dict[str, Any]:
    """Prefer saved tree-model importances; fall back to labeled MI association."""
    from sklearn.feature_selection import mutual_info_classif

    frame = dataset()
    candidate_files = ["xgboost.joblib", "lightgbm.joblib"]
    load_notes: list[str] = []
    models = {}
    for filename in candidate_files:
        path = OUTPUT_DIR / filename
        if not path.is_file():
            continue
        try:
            model, _ = load_model(path)
            tree, transformed = tree_inputs(model, model_features(frame.head(1)))
            values = getattr(tree, "feature_importances_", None)
            if values is None:
                load_notes.append(f"{filename} loaded but exposes no tree feature_importances_.")
                continue
            raw_names = list(getattr(transformed, "columns", getattr(tree, "feature_names_in_", [])))
            if len(raw_names) != len(values):
                raw_names = [f"Feature {i + 1}" for i in range(len(values))]
            items = [{"feature": str(name), "importance": float(value)} for name, value in zip(raw_names, values)]
            items.sort(key=lambda item: item["importance"], reverse=True)
            models[path.stem] = items
        except Exception as exc:
            load_notes.append(f"{filename} could not be loaded in this environment: {type(exc).__name__}.")

    if models:
        primary = next(iter(models))
        return {"method": f"Saved model: {primary}", "items": models[primary], "models": models, "note": " ".join(load_notes)}
    matrix, names = _feature_matrix(frame)
    target = pd.to_numeric(frame["target"], errors="coerce").fillna(0).astype(int).to_numpy()
    sample_indices = np.arange(len(target))
    if len(target) > 5000:
        sample_indices = np.random.RandomState(RANDOM_STATE).choice(sample_indices, 5000, replace=False)
    scores = mutual_info_classif(matrix[sample_indices], target[sample_indices], random_state=RANDOM_STATE)
    items = [{"feature": name, "importance": float(score)} for name, score in zip(names, scores)]
    items.sort(key=lambda item: item["importance"], reverse=True)
    note = "Showing univariate mutual-information association with the recorded target, not model-derived importance. " + " ".join(load_notes)
    return {"method": "Mutual information (exploratory fallback)", "interpretation": "Association only; not causal and not an explanation of a specific model prediction.", "items": items[:15], "note": note}


def risk_records(limit: int = 100) -> dict[str, Any]:
    frame = predictions().copy()
    limit = max(1, min(int(limit), 500))
    frame.insert(0, "record_id", np.arange(len(frame), dtype=int))
    for column in ("gender", "scholarship"):
        if column in frame:
            frame[column] = frame[column].map(lambda value: _category_label(column, value))
    frame["dropout_probability"] = pd.to_numeric(frame["dropout_probability"], errors="coerce").round(4)
    return {"total": int(len(frame)), "records": frame.head(limit).replace({np.nan: None}).to_dict(orient="records")}


def explain_prediction(record_id: int, model_name: str = "xgboost") -> dict[str, Any]:
    """Return SHAP values only when the saved model and SHAP runtime are usable."""
    frame = predictions()
    if record_id < 0 or record_id >= len(frame):
        raise IndexError(f"Prediction record must be between 0 and {len(frame) - 1}.")
    filename = {"xgboost": "xgboost.joblib", "lightgbm": "lightgbm.joblib"}.get(model_name.lower())
    if filename is None:
        raise ValueError("Choose either xgboost or lightgbm.")
    path = OUTPUT_DIR / filename
    record = frame.iloc[record_id]
    base = {
        "record_id": int(record_id), "model": model_name,
        "dropout_probability": None,
        "risk_level": None,
        "student_features": {
            name: (None if pd.isna(record[name]) else _category_label(name, record[name]) if name in CATEGORY_LABELS else record[name].item() if hasattr(record[name], "item") else record[name])
            for name in FEATURES
        },
    }
    if not path.is_file():
        return {**base, "available": False, "method": None, "values": [], "message": f"Saved {model_name} artifact was not found."}
    try:
        model, policy = load_model(path)
        row = model_features(frame.iloc[[record_id]])
        probability = float(model.predict_proba(row)[0, 1])
        base.update(dropout_probability=probability, risk_level=band(probability, policy) if policy else None)
        import shap

        tree, transformed = tree_inputs(model, row)
        explanation = shap.TreeExplainer(tree)(transformed)
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        values = np.asarray(values).reshape(-1)
        names = list(getattr(transformed, "columns", FEATURES))
        if len(names) != len(values):
            names = [f"Feature {i + 1}" for i in range(len(values))]
        items = [{"feature": str(name), "shap_value": float(value), "direction": "increases" if value > 0 else "decreases"} for name, value in zip(names, values)]
        items.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        baseline = float(np.asarray(explanation.base_values).reshape(-1)[-1])
        return {
            **base, "available": True, "method": "SHAP TreeExplainer", "values": items,
            "risk_policy": policy, "base_value": baseline, "output_scale": "raw margin",
            "message": "The baseline and feature contributions add up to the model's raw dropout score.",
        }
    except Exception as exc:
        return {**base, "available": False, "method": None, "values": [], "message": f"SHAP explanation could not be produced in this environment ({type(exc).__name__}). Check the model artifact/runtime compatibility and SHAP installation."}


def report_data() -> dict[str, Any]:
    return {
        "title": "Student Dropout Analytics Summary",
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "summary": summary(),
        "model_comparison": comparison(),
        "data_quality": quality(),
        "clustering": cluster_results(),
        "pca": {key: value for key, value in pca_result().items() if key != "points"},
        "feature_importance": feature_importance(),
        "explainability": global_explanations(),
    }


def global_explanations() -> dict[str, Any]:
    """Aggregate mean absolute SHAP values without exporting individual records."""
    frame = predictions()
    sample = model_features(frame.sample(n=min(100, len(frame)), random_state=RANDOM_STATE))
    results = {}
    for name in ("xgboost", "lightgbm"):
        path = OUTPUT_DIR / f"{name}.joblib"
        if not path.is_file():
            results[name] = {"available": False, "reason": "Model artifact unavailable."}
            continue
        try:
            import shap

            model, policy = load_model(path)
            tree, transformed = tree_inputs(model, sample)
            explanation = shap.TreeExplainer(tree)(transformed)
            values = np.asarray(explanation.values)
            if values.ndim == 3:
                values = values[:, :, -1]
            importance = np.abs(values).mean(axis=0)
            names = getattr(transformed, "columns", FEATURES)
            items = sorted(zip(names, importance), key=lambda item: item[1], reverse=True)
            results[name] = {
                "available": True, "sample_size": len(sample), "risk_policy": policy,
                "features": [{"feature": str(feature), "mean_absolute_shap": float(score)} for feature, score in items],
            }
        except Exception as exc:
            results[name] = {"available": False, "reason": type(exc).__name__}
    return results


def serialize_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


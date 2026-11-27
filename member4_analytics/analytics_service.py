"""Upload-driven analytics for the Student Dropout Early Warning project.

Uploaded CSVs are normalized in memory. Clustering and PCA use only student
features; outcomes and provenance are retained for interpretation and are not
used to fit unsupervised models.
"""
from __future__ import annotations

import json
import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, average_precision_score,
                             davies_bouldin_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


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
CATEGORY_LABELS = {
    "gender": {"0": "Female", "0.0": "Female", "female": "Female", "1": "Male", "1.0": "Male", "male": "Male"},
    "scholarship": {"0": "No", "0.0": "No", "no": "No", "1": "Yes", "1.0": "Yes", "yes": "Yes"},
}
MAX_CLUSTER_ROWS = 3000
MAX_PLOT_ROWS = 650
RANDOM_STATE = 42
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_ACTIVE: dict[str, Any] = {"dataset": None, "predictions": None, "metrics": None,
                           "filename": None, "source_quality": None}


class AnalyticsDataError(RuntimeError):
    """Raised when a required project output is missing or malformed."""


def _category_label(column: str, value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    cleaned = str(value).strip()
    return CATEGORY_LABELS.get(column, {}).get(cleaned.casefold(), cleaned)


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
    if _ACTIVE["dataset"] is not None:
        return _ACTIVE["dataset"]
    return _read_csv(DATASET_FILE, FEATURES + ["target", "data_source"])


@lru_cache(maxsize=1)
def predictions() -> pd.DataFrame:
    if _ACTIVE["predictions"] is not None:
        return _ACTIVE["predictions"]
    return _read_csv(PREDICTIONS_FILE, FEATURES + ["dropout_probability", "risk_level"])


@lru_cache(maxsize=1)
def model_metrics() -> pd.DataFrame:
    if _ACTIVE["metrics"] is not None:
        return _ACTIVE["metrics"]
    return _read_csv(MODEL_METRICS_FILE, ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "PR AUC", "MCC"])


@lru_cache(maxsize=1)
def cv_metrics() -> pd.DataFrame:
    if _ACTIVE["metrics"] is not None:
        return pd.DataFrame()
    path = OUTPUT_DIR / CV_METRICS_FILE
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def active_upload_state() -> dict[str, Any]:
    frame = _ACTIVE["dataset"]
    return {"has_dataset": frame is not None, "filename": _ACTIVE["filename"],
            "record_count": int(len(frame)) if frame is not None else 0,
            "message": "Upload a CSV file to generate analytics." if frame is None else "Analytics are based on the uploaded CSV."}


def _first_column(frame: pd.DataFrame, aliases: list[str]) -> str | None:
    key = lambda value: "".join(char.lower() for char in str(value) if char.isalnum())
    lookup: dict[str, str] = {}
    for name in frame.columns:
        lookup.setdefault(key(name), name)
    return next((lookup[key(alias)] for alias in aliases if key(alias) in lookup), None)


def _number_column(frame: pd.DataFrame, aliases: list[str]) -> pd.Series | None:
    column = _first_column(frame, aliases)
    return pd.to_numeric(frame[column], errors="coerce") if column else None


def _normalise_uploaded_frame(raw: pd.DataFrame, filename: str) -> pd.DataFrame:
    """Convert supported raw or prepared project CSVs to analytics features."""
    raw = raw.copy()
    raw.columns = [str(column).strip() for column in raw.columns]
    if raw.empty:
        raise ValueError("The uploaded CSV has no student rows.")
    if any(not column for column in raw.columns) or len(set(raw.columns)) != len(raw.columns):
        raise ValueError("The CSV must have non-empty, unique column names.")

    result = pd.DataFrame(index=raw.index)
    age = _number_column(raw, ["age_common", "age", "Age at enrollment", "age_at_enrollment"])
    if age is None:
        raise ValueError("Could not identify an age column. Use the Kaggle/UCI dataset or the prepared project CSV.")
    result["age"] = age

    for target_name, aliases in {
        "gender": ["gender_common", "gender", "Gender"],
        "scholarship": ["scholarship_common", "scholarship", "Scholarship holder", "Scholarship"],
    }.items():
        col = _first_column(raw, aliases)
        result[target_name] = raw[col].astype("string") if col else pd.Series(pd.NA, index=raw.index, dtype="string")

    overall = _number_column(raw, ["academic_overall", "overall_academic_score", "academic_overall_score"])
    if overall is None:
        cgpa = _number_column(raw, ["CGPA"])
        gpa = _number_column(raw, ["GPA"])
        first_grade = _number_column(raw, ["Curricular units 1st sem (grade)"])
        second_grade = _number_column(raw, ["Curricular units 2nd sem (grade)"])
        if cgpa is not None:
            overall = cgpa / 4
        elif gpa is not None:
            overall = gpa / 4
        elif first_grade is not None and second_grade is not None:
            overall = (first_grade + second_grade) / 40
    result["academic_overall"] = overall if overall is not None else np.nan

    recent = _number_column(raw, ["academic_recent", "latest_semester_score", "academic_recent_score"])
    if recent is None:
        sem_gpa = _number_column(raw, ["Semester_GPA"])
        second_grade = _number_column(raw, ["Curricular units 2nd sem (grade)"])
        recent = sem_gpa / 4 if sem_gpa is not None else (second_grade / 20 if second_grade is not None else None)
    result["academic_recent"] = recent if recent is not None else np.nan

    trend = _number_column(raw, ["academic_trend", "score_trend"])
    if trend is None:
        semester_gpa, cgpa = _number_column(raw, ["Semester_GPA"]), _number_column(raw, ["CGPA"])
        first_grade, second_grade = _number_column(raw, ["Curricular units 1st sem (grade)"]), _number_column(raw, ["Curricular units 2nd sem (grade)"])
        if semester_gpa is not None and cgpa is not None:
            trend = (semester_gpa - cgpa) / 4
        elif first_grade is not None and second_grade is not None:
            trend = (second_grade - first_grade) / 20
    result["academic_trend"] = trend if trend is not None else np.nan

    engagement = _number_column(raw, ["engagement_proxy", "engagement_rate"])
    if engagement is None:
        attendance = _number_column(raw, ["Attendance_Rate", "Attendance Rate"])
        enrolled = _number_column(raw, ["Curricular units 1st sem (enrolled)"])
        no_eval = _number_column(raw, ["Curricular units 1st sem (without evaluations)"])
        engagement = attendance / 100 if attendance is not None else (1 - no_eval / enrolled.replace(0, np.nan) if enrolled is not None and no_eval is not None else None)
    if engagement is not None:
        # Combined project exports store engagement as a percentage and use
        # -1 to mark features that are unavailable for one source.
        engagement = engagement.where(engagement >= 0)
        if engagement.max(skipna=True) > 1:
            engagement = engagement / 100
    result["engagement_proxy"] = engagement if engagement is not None else np.nan

    target_col = _first_column(raw, ["target", "target_binary_dropout", "dropout_binary", "target_binary", "Dropout", "Target", "Outcome", "Status"])
    if target_col is None:
        raise ValueError("Could not identify the outcome column. Expected Dropout, Target, or target_binary_dropout.")
    labels = raw[target_col]
    if target_col.casefold() == "target" or labels.dtype == object or str(labels.dtype).startswith("string"):
        text = labels.astype("string").str.strip().str.casefold()
        mapped = text.map({"dropout": 1, "1": 1, "yes": 1, "true": 1,
                           "graduate": 0, "0": 0, "no": 0, "false": 0,
                           "enrolled": np.nan})
        mapped = mapped.where(mapped.notna(), pd.to_numeric(labels, errors="coerce"))
        labels = mapped
    else:
        labels = pd.to_numeric(labels, errors="coerce")
    labels = pd.to_numeric(labels, errors="coerce")
    observed = set(labels.dropna().unique())
    if not observed.issubset({0, 1}) or len(observed) != 2:
        raise ValueError("The outcome must contain both dropout and non-dropout labels (0/1 or Dropout/Graduate). UCI Enrolled rows remain unresolved.")
    result["target"] = labels.astype(float)

    source_col = _first_column(raw, ["data_source", "source"])
    if source_col:
        result["data_source"] = raw[source_col].fillna("Unknown").astype(str)
    else:
        name = filename.casefold()
        inferred = "kaggle_synthetic" if "kaggle" in name else ("uci_portuguese" if "uci" in name or "portugu" in name else "uploaded")
        result["data_source"] = inferred

    usable = [column for column in FEATURES if result[column].notna().any()]
    if len(usable) < 2:
        raise ValueError("At least two usable model features are required. Include age plus academic or engagement data.")
    return result


def _evaluate_uploaded(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labeled = frame.loc[frame["target"].notna()].copy()
    y = labeled["target"].astype(int)
    counts = y.value_counts()
    if len(counts) != 2 or int(counts.min()) < 5:
        raise ValueError("At least five records from each outcome class are required for a meaningful stratified holdout evaluation.")
    feature_cols = [column for column in FEATURES if labeled[column].notna().any()]
    X = labeled[feature_cols].copy()
    categorical = [column for column in ("gender", "scholarship") if column in feature_cols]
    numeric = [column for column in feature_cols if column not in categorical]
    numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))])
    transformers = []
    if numeric:
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        transformers.append(("categorical", categorical_pipe, categorical))
    transform = ColumnTransformer(transformers)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    models = [
        ("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE)),
        ("K-Nearest Neighbours", KNeighborsClassifier(n_neighbors=min(5, len(X_train)))),
        ("Decision Tree", DecisionTreeClassifier(class_weight="balanced", max_depth=6, min_samples_leaf=2, random_state=RANDOM_STATE)),
    ]
    rows: list[dict[str, Any]] = []
    score_frames: list[pd.DataFrame] = []
    for name, estimator in models:
        model = Pipeline([("preprocess", transform), ("model", estimator)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        classes = list(model.named_steps["model"].classes_)
        probability = model.predict_proba(X_test)[:, classes.index(1)]
        rows.append({"Model": name,
                     "Accuracy": float(accuracy_score(y_test, pred)),
                     "Precision": float(precision_score(y_test, pred, zero_division=0)),
                     "Recall": float(recall_score(y_test, pred, zero_division=0)),
                     "F1 Score": float(f1_score(y_test, pred, zero_division=0)),
                     "ROC AUC": float(roc_auc_score(y_test, probability)),
                     "PR AUC": float(average_precision_score(y_test, probability)),
                     "MCC": float(matthews_corrcoef(y_test, pred)),
                     "Evaluation": "Stratified 80/20 holdout"})
        test_rows = labeled.loc[X_test.index, FEATURES].copy()
        test_rows["target"] = y_test
        test_rows["dropout_probability"] = probability
        test_rows["_model"] = name
        score_frames.append(test_rows)
    metrics = pd.DataFrame(rows)
    best = metrics.sort_values("ROC AUC", ascending=False).iloc[0]["Model"]
    predictions = next(item for item in score_frames if item["_model"].iloc[0] == best).copy()
    ranks = predictions["dropout_probability"].rank(method="first", pct=True)
    predictions["risk_level"] = pd.cut(ranks, bins=[0, 1/3, 2/3, 1.000001], labels=["Low Risk", "Medium Risk", "High Risk"], include_lowest=True).astype(str)
    predictions["actual_dropout"] = predictions["target"].astype(int)
    predictions = predictions.drop(columns=["_model"])
    return metrics, predictions


def load_uploaded_dataset(content: bytes, filename: str) -> dict[str, Any]:
    if not filename.casefold().endswith(".csv"):
        raise ValueError("Please upload a .csv file.")
    if not content:
        raise ValueError("The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("The CSV exceeds the 20 MB upload limit.")
    try:
        # The Python parser is required to detect comma versus semicolon files;
        # pandas does not support low_memory with engine="python".
        raw = pd.read_csv(io.BytesIO(content), sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not read this CSV: {exc}") from exc
    source_missing = raw.isna().sum()
    source_quality = {
        "row_count": int(len(raw)),
        "column_count": int(len(raw.columns)),
        "columns": [
            {"name": str(column), "dtype": str(raw[column].dtype),
             "missing": int(source_missing[column]),
             "missing_percent": round(float(source_missing[column] * 100 / max(len(raw), 1)), 2),
             "unique": int(raw[column].nunique(dropna=True))}
            for column in raw.columns
        ],
        "duplicate_rows": int(raw.duplicated().sum()),
        "missing_cells": int(source_missing.sum()),
    }
    normalized = _normalise_uploaded_frame(raw, filename)
    metrics, prediction_frame = _evaluate_uploaded(normalized)
    _ACTIVE.update({"dataset": normalized, "predictions": prediction_frame,
                    "metrics": metrics, "filename": Path(filename).name,
                    "source_quality": source_quality})
    for cached in (dataset, predictions, model_metrics, cv_metrics, cluster_results, pca_result):
        cached.cache_clear()
    best = metrics.sort_values("ROC AUC", ascending=False).iloc[0]
    return {"filename": Path(filename).name, "record_count": int(len(normalized)),
            "labeled_records": int(normalized["target"].notna().sum()),
            "feature_count": int(sum(normalized[column].notna().any() for column in FEATURES)),
            "evaluated_models": int(len(metrics)), "best_model": str(best["Model"]),
            "best_roc_auc": round(float(best["ROC AUC"]), 4)}


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}


def summary() -> dict[str, Any]:
    frame = dataset()
    risk = predictions()
    target = pd.to_numeric(frame["target"], errors="coerce")
    metrics = model_metrics().sort_values("ROC AUC", ascending=False)
    missing = frame.isna().sum()
    source_quality = _ACTIVE["source_quality"]
    duplicate_rows = int(source_quality["duplicate_rows"]) if source_quality else int(frame.duplicated().sum())
    missing_values = ({str(item["name"]): int(item["missing"]) for item in source_quality["columns"]}
                      if source_quality else {str(k): int(v) for k, v in missing.items()})
    missing_cells = int(source_quality["missing_cells"]) if source_quality else int(missing.sum())
    return {
        "record_count": int(len(frame)),
        "feature_count": int(sum(frame[name].notna().any() for name in FEATURES)),
        "features": [name for name in FEATURES if frame[name].notna().any()],
        "dataset_name": _ACTIVE["filename"],
        "dropout_count": int(target.eq(1).sum()),
        "retained_count": int(target.eq(0).sum()),
        "dropout_rate": round(float(target.mean() * 100), 2),
        "class_distribution": _counts(target.map({0: "Retained", 1: "Dropout"}).fillna("Unknown")),
        "source_distribution": _counts(frame["data_source"].fillna("Unknown")),
        "risk_distribution": _counts(risk["risk_level"].fillna("Unknown")),
        "missing_values": missing_values,
        "missing_cells": missing_cells,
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
    if _ACTIVE["source_quality"] is not None:
        return _ACTIVE["source_quality"]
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
    available = [name for name in FEATURES if name in frame and frame[name].notna().any()]
    if len(available) < 2:
        raise AnalyticsDataError("At least two usable feature columns are required for this analysis.")
    raw = frame[available].copy()
    categorical = [name for name in ("gender", "scholarship") if name in raw]
    for name in categorical:
        raw[name] = raw[name].map(lambda value: _category_label(name, value)).astype("string").fillna("Missing").astype(str)
    numeric = [name for name in available if name not in categorical]
    for name in numeric:
        raw[name] = pd.to_numeric(raw[name], errors="coerce")
    if numeric:
        raw[numeric] = SimpleImputer(strategy="median").fit_transform(raw[numeric])
    encoded = pd.get_dummies(raw, columns=categorical, dtype=float)
    values = encoded.to_numpy(dtype=float)
    values = StandardScaler().fit_transform(values)
    return values, [str(column) for column in encoded.columns]


@lru_cache(maxsize=1)
def cluster_results() -> dict[str, Any]:
    frame = _sample()
    matrix, _ = _feature_matrix(frame)
    if len(frame) < 3:
        raise AnalyticsDataError("At least three usable records are required for clustering.")
    candidate_counts = list(range(2, min(7, len(frame))))
    count_diagnostics = []
    for candidate_k in candidate_counts:
        candidate = KMeans(n_clusters=candidate_k, random_state=RANDOM_STATE, n_init=5)
        candidate_labels = candidate.fit_predict(matrix)
        count_diagnostics.append({
            "clusters": candidate_k,
            "inertia": round(float(candidate.inertia_), 3),
            "silhouette": round(float(silhouette_score(matrix, candidate_labels, sample_size=min(1000, len(candidate_labels)), random_state=RANDOM_STATE)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(matrix, candidate_labels)), 4),
        })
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
        diagnostics = {
            "silhouette": round(float(silhouette_score(matrix, labels, sample_size=min(1000, len(labels)), random_state=RANDOM_STATE)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(matrix, labels)), 4),
            "adjusted_rand_vs_target": round(float(adjusted_rand_score(outcomes.dropna().astype(int), labels[outcomes.notna().to_numpy()])), 4) if outcomes.notna().any() else None,
        }
        clusters = []
        for label in sorted(np.unique(labels)):
            selected = labels == label
            rows = frame.loc[selected]
            dropouts = pd.to_numeric(rows["target"], errors="coerce")
            clusters.append({
                "cluster": int(label),
                "records": int(selected.sum()),
                "dropout_rate": round(float(dropouts.mean() * 100), 2),
                "mean_academic_overall": round(float(pd.to_numeric(rows["academic_overall"], errors="coerce").mean()), 3),
                "mean_engagement": round(float(pd.to_numeric(rows["engagement_proxy"], errors="coerce").mean()), 3),
                "sources": _counts(rows["data_source"].fillna("Unknown")),
            })
        results["algorithms"][name] = {"diagnostics": diagnostics, "clusters": clusters}
    return results


@lru_cache(maxsize=1)
def pca_result() -> dict[str, Any]:
    frame = _sample()
    matrix, _ = _feature_matrix(frame)
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        raise AnalyticsDataError("At least two rows and two encoded features are required for PCA.")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    scores = pca.fit_transform(matrix)
    target_values = pd.to_numeric(frame["target"], errors="coerce")
    points = pd.DataFrame({
        "pc1": scores[:, 0], "pc2": scores[:, 1],
        "target": target_values,
        "source": frame["data_source"].fillna("Unknown").astype(str),
    })
    if len(points) > MAX_PLOT_ROWS:
        points = points.sample(n=MAX_PLOT_ROWS, random_state=RANDOM_STATE)
    return {
        "sample_size": int(len(frame)),
        "plot_size": int(len(points)),
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "points": [
            {"pc1": round(float(row.pc1), 4), "pc2": round(float(row.pc2), 4),
             "target": None if pd.isna(row.target) else int(row.target), "source": str(row.source)}
            for row in points.itertuples(index=False)
        ],
    }


def feature_importance() -> dict[str, Any]:
    """Prefer saved tree-model importances; fall back to labeled MI association."""
    import joblib

    from sklearn.feature_selection import mutual_info_classif

    frame = dataset()
    candidate_files = [] if _ACTIVE["dataset"] is not None else ["xgboost.joblib", "lightgbm.joblib"]
    load_notes: list[str] = []
    for filename in candidate_files:
        path = OUTPUT_DIR / filename
        if not path.is_file():
            continue
        try:
            model = joblib.load(path)
            values = getattr(model, "feature_importances_", None)
            if values is None and hasattr(model, "named_steps"):
                last = list(model.named_steps.values())[-1]
                values = getattr(last, "feature_importances_", None)
            if values is None:
                load_notes.append(f"{filename} loaded but exposes no tree feature_importances_.")
                continue
            raw_names = list(getattr(model, "feature_names_in_", []))
            if len(raw_names) != len(values):
                raw_names = [f"Feature {i + 1}" for i in range(len(values))]
            items = [{"feature": str(name), "importance": float(value)} for name, value in zip(raw_names, values)]
            items.sort(key=lambda item: item["importance"], reverse=True)
            return {"method": f"Saved model: {filename}", "interpretation": "Model-reported tree importance; association is not causation.", "items": items[:15], "note": None}
        except Exception as exc:
            load_notes.append(f"{filename} could not be loaded in this environment: {type(exc).__name__}.")

    target_series = pd.to_numeric(frame["target"], errors="coerce")
    usable = target_series.notna().to_numpy()
    matrix, names = _feature_matrix(frame.loc[usable].reset_index(drop=True))
    target = target_series.loc[usable].astype(int).to_numpy()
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
    if _ACTIVE["dataset"] is not None:
        if model_name.lower() not in {"best", "logistic_regression", "knn", "decision_tree"}:
            raise ValueError("Choose the best evaluated model or one of the uploaded models.")
        best_name = str(_ACTIVE["metrics"].sort_values("ROC AUC", ascending=False).iloc[0]["Model"])
        model_label = best_name if model_name.lower() == "best" else model_name.replace("_", " ").title()
        filename = None
        path = None
    else:
        filename = {"xgboost": "xgboost.joblib", "lightgbm": "lightgbm.joblib"}.get(model_name.lower())
        if filename is None:
            raise ValueError("Choose either xgboost or lightgbm.")
        path = OUTPUT_DIR / filename
        model_label = model_name
    record = frame.iloc[record_id]
    base = {
        "record_id": int(record_id), "model": model_label,
        "dropout_probability": float(record["dropout_probability"]),
        "risk_level": str(record["risk_level"]),
        "student_features": {
            name: (None if pd.isna(record[name]) else _category_label(name, record[name]) if name in CATEGORY_LABELS else record[name].item() if hasattr(record[name], "item") else record[name])
            for name in FEATURES
        },
    }
    if _ACTIVE["dataset"] is not None:
        return {**base, "available": False, "method": None, "values": [],
                "message": "Individual SHAP explanations are not generated for the uploaded holdout models. Use the feature association tab for an exploratory global view."}
    assert path is not None and filename is not None
    if not path.is_file():
        return {**base, "available": False, "method": None, "values": [], "message": f"Saved {model_name} artifact was not found."}
    try:
        import joblib
        import shap

        model = joblib.load(path)
        row = pd.DataFrame([{name: record[name] for name in FEATURES}])
        explainer = shap.TreeExplainer(model)
        explanation = explainer(row)
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]
        values = np.asarray(values).reshape(-1)
        names = list(getattr(explanation, "feature_names", None) or FEATURES)
        if len(names) != len(values):
            names = [f"Feature {i + 1}" for i in range(len(values))]
        items = [{"feature": str(name), "shap_value": float(value), "direction": "increases" if value > 0 else "decreases"} for name, value in zip(names, values)]
        items.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        return {**base, "available": True, "method": "SHAP TreeExplainer", "values": items, "message": "Positive and negative values show contribution direction in the model's output scale."}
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
    }


def serialize_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


"""Train and evaluate three leakage-aware dropout classifiers.

The datasets are modelled separately because their feature meanings and target
definitions differ. UCI results are reported at enrolment, after semester one,
and after semester two. Kaggle results use its available feature groups.

Run from the repository root after downloading the data:
    python -m ml.train_models
    python -m ml.train_models --uci data/raw/uci_portuguese.csv \
        --kaggle data/raw/kaggle_synthetic.csv --output data/experiments
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "experiments"
SEED = 42
TEST_SIZE = 0.20
DROP_OUTCOME = "Dropout"


def _normalise_header(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip())


def _uci_groups(frame: pd.DataFrame) -> tuple[dict[str, list[str]], str, pd.DataFrame]:
    """Build UCI stage feature sets from the checked-in feature manifest."""
    cfg = json.loads((ROOT / "config" / "feature_groups.json").read_text(encoding="utf-8"))
    groups = cfg["uci_portuguese"]
    target = "Target"
    if target not in frame:
        raise ValueError("UCI data must contain the target column 'Target'.")
    enrollment = list(groups["enrollment"])
    sem1 = list(groups["first_semester"])
    sem2 = list(groups["second_semester"])
    # Treat numeric code fields as nominal categories; their integer values do
    # not imply a meaningful distance or ordering.
    categorical = {
        "Marital status", "Application mode", "Application order", "Course",
        "Daytime/evening attendance", "Previous qualification", "Nacionality",
        "Mother's qualification", "Father's qualification", "Mother's occupation",
        "Father's occupation", "Displaced", "Educational special needs", "Debtor",
        "Tuition fees up to date", "Gender", "Scholarship holder", "International",
    }
    for col in [*enrollment, *sem1, *sem2]:
        if col not in frame:
            raise ValueError(f"UCI dataset is missing expected feature: {col}")
    features = frame.drop(columns=[target]).copy()
    for col in categorical & set(features.columns):
        features[col] = features[col].astype("string")
    # Enrollment-time features: no semester outcomes are included.
    stages: dict[str, list[str]] = {"enrollment": enrollment.copy()}
    # Engineered progress measures are added only once the relevant semester
    # has finished, so they cannot leak future information into earlier stages.
    for term, cols in ((1, sem1), (2, sem2)):
        approved = f"Curricular units {term}{'st' if term == 1 else 'nd'} sem (approved)"
        enrolled = f"Curricular units {term}{'st' if term == 1 else 'nd'} sem (enrolled)"
        no_eval = f"Curricular units {term}{'st' if term == 1 else 'nd'} sem (without evaluations)"
        rate = f"semester_{term}_approval_rate"
        eval_rate = f"semester_{term}_evaluation_rate"
        features[rate] = pd.to_numeric(features[approved], errors="coerce") / pd.to_numeric(features[enrolled], errors="coerce").replace(0, np.nan)
        features[eval_rate] = 1 - pd.to_numeric(features[no_eval], errors="coerce") / pd.to_numeric(features[enrolled], errors="coerce").replace(0, np.nan)
        stages[f"after_semester_{term}"] = stages["enrollment"] + (sem1 if term == 1 else sem1 + sem2)
        stages[f"after_semester_{term}"].extend([rate, eval_rate])
    first_grade = "Curricular units 1st sem (grade)"
    second_grade = "Curricular units 2nd sem (grade)"
    features["semester_grade_trend"] = pd.to_numeric(features[second_grade], errors="coerce") - pd.to_numeric(features[first_grade], errors="coerce")
    stages["after_semester_2"].append("semester_grade_trend")
    # Every stage only selects columns available by that stage.
    return stages, target, features


def _kaggle_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, list[str]]]:
    target = "Dropout"
    if target not in frame:
        raise ValueError("Kaggle data must contain the target column 'Dropout'.")
    y = pd.to_numeric(frame[target], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        raise ValueError("Kaggle Dropout target must contain only 0 and 1.")
    X = frame.drop(columns=[target, "Student_ID"], errors="ignore").copy()
    # Fixed, row-local engineering only; no full-dataset statistics are used.
    if {"Semester_GPA", "CGPA"}.issubset(X.columns):
        X["semester_cumulative_gpa_gap"] = pd.to_numeric(X["Semester_GPA"], errors="coerce") - pd.to_numeric(X["CGPA"], errors="coerce")
    if {"Travel_Time_Minutes", "Study_Hours_per_Day"}.issubset(X.columns):
        study_minutes = 60 * pd.to_numeric(X["Study_Hours_per_Day"], errors="coerce")
        X["travel_to_study_time_ratio"] = pd.to_numeric(X["Travel_Time_Minutes"], errors="coerce").div(study_minutes.replace(0, np.nan))
    if "Assignment_Delay_Days" in X:
        delay = pd.to_numeric(X["Assignment_Delay_Days"], errors="coerce")
        X["assignment_delay_band"] = pd.cut(delay, [-np.inf, 0, 3, 7, np.inf], labels=["on_time", "1_to_3_days", "4_to_7_days", "over_7_days"]).astype("string")
    original = {
        "background": [c for c in ["Age", "Gender", "Family_Income", "Scholarship", "Department", "Parental_Education"] if c in X],
        "behavioral": [c for c in ["Internet_Access", "Study_Hours_per_Day", "Attendance_Rate", "Assignment_Delay_Days", "Travel_Time_Minutes", "Part_Time_Job", "Stress_Index"] if c in X],
        "academic": [c for c in ["GPA", "Semester_GPA", "CGPA", "Semester"] if c in X],
    }
    # Attach engineered fields to their logically related groups.
    if "semester_cumulative_gpa_gap" in X:
        original["academic"].append("semester_cumulative_gpa_gap")
    if "travel_to_study_time_ratio" in X:
        original["behavioral"].append("travel_to_study_time_ratio")
    if "assignment_delay_band" in X:
        original["behavioral"].append("assignment_delay_band")
    # Preserve any legitimate feature that was not part of the known groups.
    assigned = {c for cols in original.values() for c in cols}
    original["other"] = [c for c in X.columns if c not in assigned]
    return X, y.astype("int8"), original


def _make_pipeline(model_name: str) -> tuple[Pipeline, dict[str, list[Any]]]:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([
        ("numeric", numeric, make_numeric_selector),
        ("categorical", categorical, make_categorical_selector),
    ], remainder="drop")
    if model_name == "logistic_regression":
        estimator = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
        grid = {"model__C": [0.1, 1.0, 10.0]}
    elif model_name == "knn":
        estimator = KNeighborsClassifier()
        grid = {"model__n_neighbors": [5, 11, 21], "model__weights": ["uniform", "distance"]}
    elif model_name == "decision_tree":
        estimator = DecisionTreeClassifier(class_weight="balanced", random_state=SEED)
        grid = {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [2, 10]}
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)]), grid


def make_numeric_selector(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=["number", "bool"]).columns.tolist()


def make_categorical_selector(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=["object", "category", "string"]).columns.tolist()


def _evaluate(y_true: pd.Series, prediction: np.ndarray, probability: np.ndarray, labels: list[Any], positive_label: Any | None) -> dict[str, Any]:
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, prediction, labels=labels, zero_division=0)
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_precision": float(precision_score(y_true, prediction, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, prediction, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, prediction, average="weighted", zero_division=0)),
        "matthews_correlation": float(matthews_corrcoef(y_true, prediction)),
        "class_metrics": {str(label): {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i])} for i, label in enumerate(labels)},
    }
    if positive_label is not None:
        positive_idx = labels.index(positive_label)
        binary_true = (np.asarray(y_true) == positive_label).astype(int)
        result["dropout_precision"] = float(precision_score(binary_true, np.asarray(prediction) == positive_label, zero_division=0))
        result["dropout_recall"] = float(recall_score(binary_true, np.asarray(prediction) == positive_label, zero_division=0))
        result["dropout_f1"] = float(f1_score(binary_true, np.asarray(prediction) == positive_label, zero_division=0))
        result["dropout_pr_auc"] = float(average_precision_score(binary_true, probability[:, positive_idx]))
        risk_count = max(1, int(np.ceil(0.20 * len(binary_true))))
        risk_order = np.argsort(probability[:, positive_idx])[::-1][:risk_count]
        result["precision_at_top_20_percent"] = float(binary_true[risk_order].mean())
        if len(labels) == 2:
            result["dropout_roc_auc"] = float(roc_auc_score(binary_true, probability[:, positive_idx]))
    return result


def _run_experiment(X: pd.DataFrame, y: pd.Series, dataset: str, stage: str, output: Path, cv_folds: int) -> list[dict[str, Any]]:
    if y.nunique() < 2 or y.value_counts().min() < cv_folds:
        raise ValueError(f"{dataset}/{stage}: every class needs at least {cv_folds} rows for stratified CV.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    labels = sorted(pd.unique(y))
    scoring = "f1_macro" if len(labels) > 2 else "f1"
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    exp_dir = output / dataset / stage
    exp_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for name in ("logistic_regression", "knn", "decision_tree"):
        pipe, grid = _make_pipeline(name)
        search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True, error_score="raise")
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        prob = best.predict_proba(X_test)
        positive = DROP_OUTCOME if DROP_OUTCOME in labels else (1 if 1 in labels else None)
        metrics = _evaluate(y_test, pred, prob, labels, positive)
        metrics.update({"dataset": dataset, "stage": stage, "model": name,
                        "cv_scoring": scoring, "cv_best_score": float(search.best_score_),
                        "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                        "best_parameters": search.best_params_, "train_rows": len(X_train),
                        "test_rows": len(X_test), "feature_count": X.shape[1],
                        "random_seed": SEED, "test_fraction": TEST_SIZE})
        slug = name
        joblib.dump(best, exp_dir / f"{slug}.joblib")
        pd.DataFrame(confusion_matrix(y_test, pred, labels=labels), index=[f"true_{v}" for v in labels], columns=[f"pred_{v}" for v in labels]).to_csv(exp_dir / f"{slug}_confusion_matrix.csv")
        pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred, **{f"probability_{label}": prob[:, i] for i, label in enumerate(labels)}}).to_csv(exp_dir / f"{slug}_test_predictions.csv", index=False)
        (exp_dir / f"{slug}_classification_report.json").write_text(json.dumps(classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0), indent=2), encoding="utf-8")
        (exp_dir / f"{slug}_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
        rows.append(metrics)
    return rows


def train(uci_path: Path, kaggle_path: Path, output: Path, cv_folds: int = 5) -> pd.DataFrame:
    all_metrics: list[dict[str, Any]] = []
    if uci_path.exists():
        uci = pd.read_csv(uci_path, sep=None, engine="python", low_memory=False)
        uci.columns = [_normalise_header(c) for c in uci.columns]
        stages, target, features = _uci_groups(uci)
        for stage, columns in stages.items():
            subset = uci.loc[uci[target].notna()]
            labels = subset[target].astype("string").str.strip()
            all_metrics.extend(_run_experiment(features.loc[subset.index, columns], labels,
                                                "uci_portuguese", stage, output, cv_folds))
    else:
        print(f"UCI data not found; skipped: {uci_path}")
    if kaggle_path.exists():
        kaggle = pd.read_csv(kaggle_path, low_memory=False)
        kaggle.columns = [_normalise_header(c) for c in kaggle.columns]
        X, y, groups = _kaggle_data(kaggle)
        for group, columns in [*groups.items(), ("all_features", list(X.columns))]:
            if not columns:
                continue
            all_metrics.extend(_run_experiment(X[columns], y, "kaggle_synthetic", group, output, cv_folds))
    else:
        print(f"Kaggle data not found; skipped: {kaggle_path}")
    if not all_metrics:
        raise FileNotFoundError("No dataset was found. Run `python download_datasets.py` first or pass dataset paths.")
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(all_metrics)
    result.to_csv(output / "model_comparison.csv", index=False)
    (output / "run_metadata.json").write_text(json.dumps({
        "seed": SEED, "test_fraction": TEST_SIZE, "cv_folds": cv_folds,
        "models": ["logistic_regression", "knn", "decision_tree"],
        "target_policy": "UCI three-class outcome kept intact; Kaggle Dropout 1 is positive.",
        "uci_path": str(uci_path), "kaggle_path": str(kaggle_path),
    }, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uci", type=Path, default=ROOT / "data" / "raw" / "uci_portuguese.csv")
    parser.add_argument("--kaggle", type=Path, default=ROOT / "data" / "raw" / "kaggle_synthetic.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    metrics = train(args.uci, args.kaggle, args.output, args.cv_folds)
    display = [c for c in ["dataset", "stage", "model", "accuracy", "macro_f1", "dropout_f1", "dropout_recall", "dropout_pr_auc"] if c in metrics]
    print(metrics[display].to_string(index=False))


if __name__ == "__main__":
    main()

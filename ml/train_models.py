"""Phase 3 & 4: Train Logistic Regression and KNN Pipelines with Stratified CV."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from ml.data_prep import (
    CATEGORICAL_FEATURES,
    DEFAULT_UCI_EXP_DIR,
    INDICATOR_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    build_feature_preprocessor,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"


def load_training_data(exp_dir: Path = DEFAULT_UCI_EXP_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw (un-transformed) training split and binary target."""
    X_train = pd.read_csv(exp_dir / "raw_X_train.csv", low_memory=False)
    for col in CATEGORICAL_FEATURES:
        if col in X_train.columns:
            X_train[col] = X_train[col].astype(str)
    y_train = pd.read_csv(exp_dir / "y_train.csv")["target_binary_dropout"].astype(int)
    return X_train, y_train


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = RANDOM_SEED,
    cv_splits: int = 5,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train and tune a complete Pipeline(preprocessor + LogisticRegression) via StratifiedKFold."""
    ind_cols = [c for c in INDICATOR_FEATURES if c in X_train.columns]
    pipe = Pipeline([
        ("preprocessor", build_feature_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, ind_cols)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=seed)),
    ])
    param_grid = {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__class_weight": ["balanced", None],
        "classifier__solver": ["lbfgs"],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    cv_summary = [
        {
            "params": params,
            "mean_cv_roc_auc": round(float(mean_score), 6),
            "std_cv_roc_auc": round(float(std_score), 6),
        }
        for params, mean_score, std_score in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
        )
    ]
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_roc_auc": round(float(search.best_score_), 6),
        "cv_folds": cv_splits,
        "cv_results": cv_summary,
    }


def train_knn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = RANDOM_SEED,
    cv_splits: int = 5,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train and tune a complete Pipeline(preprocessor + KNeighborsClassifier) via StratifiedKFold."""
    ind_cols = [c for c in INDICATOR_FEATURES if c in X_train.columns]
    pipe = Pipeline([
        ("preprocessor", build_feature_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, ind_cols)),
        ("classifier", KNeighborsClassifier()),
    ])
    param_grid = {
        "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["euclidean", "manhattan"],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    cv_summary = [
        {
            "params": params,
            "mean_cv_roc_auc": round(float(mean_score), 6),
            "std_cv_roc_auc": round(float(std_score), 6),
        }
        for params, mean_score, std_score in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
        )
    ]
    return search.best_estimator_, {
        "best_params": search.best_params_,
        "best_cv_roc_auc": round(float(search.best_score_), 6),
        "cv_folds": cv_splits,
        "cv_results": cv_summary,
    }


def _atomic_joblib_dump(obj: Any, target_path: Path) -> None:
    """Write joblib artifact to a temporary file and atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def train_all_models(
    exp_dir: Path = DEFAULT_UCI_EXP_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    seed: int = RANDOM_SEED,
    persist_to_db: bool = True,
    version_suffix: str | None = None,
) -> dict[str, Any]:
    """Train both Logistic Regression and KNN on identical training splits, save versioned pipelines,
    atomically update active artifacts, and optionally register versions in PostgreSQL.
    """
    X_train, y_train = load_training_data(exp_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = models_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    lr_pipeline, lr_info = train_logistic_regression(X_train, y_train, seed=seed)
    knn_pipeline, knn_info = train_knn(X_train, y_train, seed=seed)

    stamp = version_suffix or datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    lr_tag = f"lr-uci-{stamp}"
    knn_tag = f"knn-uci-{stamp}"

    lr_version_path = versions_dir / f"{lr_tag}.joblib"
    knn_version_path = versions_dir / f"{knn_tag}.joblib"
    _atomic_joblib_dump(lr_pipeline, lr_version_path)
    _atomic_joblib_dump(knn_pipeline, knn_version_path)

    lr_path = models_dir / "logistic_regression_uci_binary.joblib"
    knn_path = models_dir / "knn_uci_binary.joblib"
    _atomic_joblib_dump(lr_pipeline, lr_path)
    _atomic_joblib_dump(knn_pipeline, knn_path)

    metadata = {
        "dataset": "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)",
        "prediction_timeframe": "End of Year 1",
        "random_seed": seed,
        "train_rows": int(len(X_train)),
        "input_features": list(X_train.columns),
        "models": {
            "logistic_regression": {
                "version_tag": lr_tag,
                "path": str(lr_path.relative_to(BASE_DIR)) if lr_path.is_relative_to(BASE_DIR) else str(lr_path),
                "versioned_path": str(lr_version_path.relative_to(BASE_DIR)) if lr_version_path.is_relative_to(BASE_DIR) else str(lr_version_path),
                **lr_info,
            },
            "knn": {
                "version_tag": knn_tag,
                "path": str(knn_path.relative_to(BASE_DIR)) if knn_path.is_relative_to(BASE_DIR) else str(knn_path),
                "versioned_path": str(knn_version_path.relative_to(BASE_DIR)) if knn_version_path.is_relative_to(BASE_DIR) else str(knn_version_path),
                **knn_info,
            },
        },
    }
    (models_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if persist_to_db:
        try:
            from ml.db import check_db_connection, get_session_factory, init_db
            from ml.db_service import register_model_version

            if check_db_connection()["connected"]:
                init_db()
                Session = get_session_factory()
                with Session() as session:
                    register_model_version(
                        session,
                        version_tag=lr_tag,
                        model_name="logistic_regression",
                        artifact_path=metadata["models"]["logistic_regression"]["versioned_path"],
                        hyperparameters=lr_info["best_params"],
                        cv_roc_auc=lr_info["best_cv_roc_auc"],
                        train_rows=int(len(X_train)),
                        random_seed=seed,
                        activate=True,
                    )
                    register_model_version(
                        session,
                        version_tag=knn_tag,
                        model_name="knn",
                        artifact_path=metadata["models"]["knn"]["versioned_path"],
                        hyperparameters=knn_info["best_params"],
                        cv_roc_auc=knn_info["best_cv_roc_auc"],
                        train_rows=int(len(X_train)),
                        random_seed=seed,
                        activate=True,
                    )
        except Exception:
            # Never crash CLI training if optional DB env is absent; API caller handles DB explicitly
            pass

    return metadata


if __name__ == "__main__":
    meta = train_all_models()
    print("Logistic Regression best params:", meta["models"]["logistic_regression"]["best_params"])
    print("Logistic Regression CV ROC-AUC:", meta["models"]["logistic_regression"]["best_cv_roc_auc"])
    print("KNN best params:", meta["models"]["knn"]["best_params"])
    print("KNN CV ROC-AUC:", meta["models"]["knn"]["best_cv_roc_auc"])


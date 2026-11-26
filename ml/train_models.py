"""Phase 3 & 4: Train Logistic Regression and KNN Pipelines with Stratified CV."""
from __future__ import annotations

import json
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


def train_all_models(
    exp_dir: Path = DEFAULT_UCI_EXP_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train both Logistic Regression and KNN on identical training splits and save pipelines."""
    X_train, y_train = load_training_data(exp_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    lr_pipeline, lr_info = train_logistic_regression(X_train, y_train, seed=seed)
    knn_pipeline, knn_info = train_knn(X_train, y_train, seed=seed)

    lr_path = models_dir / "logistic_regression_uci_binary.joblib"
    knn_path = models_dir / "knn_uci_binary.joblib"
    joblib.dump(lr_pipeline, lr_path)
    joblib.dump(knn_pipeline, knn_path)

    metadata = {
        "dataset": "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)",
        "prediction_timeframe": "End of Year 1",
        "random_seed": seed,
        "train_rows": int(len(X_train)),
        "input_features": list(X_train.columns),
        "models": {
            "logistic_regression": {
                "path": str(lr_path.relative_to(BASE_DIR)) if lr_path.is_relative_to(BASE_DIR) else str(lr_path),
                **lr_info,
            },
            "knn": {
                "path": str(knn_path.relative_to(BASE_DIR)) if knn_path.is_relative_to(BASE_DIR) else str(knn_path),
                **knn_info,
            },
        },
    }
    (models_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = train_all_models()
    print("Logistic Regression best params:", meta["models"]["logistic_regression"]["best_params"])
    print("Logistic Regression CV ROC-AUC:", meta["models"]["logistic_regression"]["best_cv_roc_auc"])
    print("KNN best params:", meta["models"]["knn"]["best_params"])
    print("KNN CV ROC-AUC:", meta["models"]["knn"]["best_cv_roc_auc"])


"""Train and evaluate Member 4 models from the combined binary dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier
import joblib

from . import analytics_service as service
from .risk import band, select_policy


def training_data(source: Path) -> pd.DataFrame:
    frame = pd.read_csv(source, low_memory=False)
    if set(service.FEATURES + ["target", "data_source"]) <= set(frame.columns):
        return frame
    # The team's combined feature-engineering export uses these column names.
    mapping = {
        "age_common": "age", "gender_common": "gender", "scholarship_common": "scholarship",
        "overall_academic_score": "academic_overall", "latest_semester_score": "academic_recent",
        "score_trend": "academic_trend", "engagement_rate": "engagement_proxy",
        "dropout_binary": "target", "source": "data_source",
    }
    missing = sorted(mapping.keys() - set(frame.columns))
    if missing:
        raise ValueError(f"Expected the canonical or combined feature-engineering schema. Missing: {', '.join(missing)}")
    frame = frame[list(mapping)].rename(columns=mapping)
    source_labels = frame["data_source"].astype("string").str.strip().str.casefold()
    if not source_labels.isin(["kaggle", "uci"]).all():
        raise ValueError("The combined feature-engineering schema expects Kaggle and UCI source labels.")
    academic = ["academic_overall", "academic_recent", "academic_trend"]
    frame[academic] = frame[academic] / 100
    engagement = pd.to_numeric(frame["engagement_proxy"], errors="coerce")
    frame["engagement_proxy"] = engagement.where(engagement >= 0).mask(source_labels.eq("kaggle"), engagement / 100)
    return frame


def train(source: Path, output: Path) -> None:
    frame = training_data(source)
    target = pd.to_numeric(frame["target"], errors="raise")
    if target.isna().any() or set(target.unique()) != {0, 1}:
        raise ValueError("Training requires both binary target values (0 and 1) and no missing labels.")
    features = service.model_features(frame)
    groups = pd.util.hash_pandas_object(features, index=False)
    if groups.groupby(target).nunique().min() < 5:
        raise ValueError("Training needs at least five distinct feature groups for each outcome.")
    partitions = [
        indices for _, indices in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(features, target, groups)
    ]
    validation_idx, holdout_idx = partitions[:2]
    train_idx = frame.index.difference([index for split in partitions[:2] for index in split])
    if any(target.loc[indices].nunique() != 2 for indices in (train_idx, validation_idx, holdout_idx)):
        raise ValueError("Each grouped split must contain both outcomes.")
    x_train, y_train = features.loc[train_idx], target.loc[train_idx]
    training_groups = groups.loc[train_idx]
    folds = min(5, int(training_groups.groupby(y_train).nunique().min()))
    if folds < 2:
        raise ValueError("Training needs at least two examples of each class after splitting.")
    metrics, cv_metrics, artifacts, holdout_scores = [], [], {}, {}
    evaluation = {
        "Accuracy": accuracy_score, "Precision": lambda y, p: precision_score(y, p, zero_division=0),
        "Recall": lambda y, p: recall_score(y, p, zero_division=0),
        "F1 Score": lambda y, p: f1_score(y, p, zero_division=0), "MCC": matthews_corrcoef,
    }
    estimators = {
        "XGBoost": XGBClassifier(n_estimators=150, max_depth=4, random_state=42, n_jobs=1),
        "LightGBM": LGBMClassifier(n_estimators=150, num_leaves=15, random_state=42, n_jobs=1, verbosity=-1),
    }
    for name, estimator in estimators.items():
        preprocessing = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), service.NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), service.CATEGORICAL_FEATURES),
        ], verbose_feature_names_out=False).set_output(transform="pandas")
        pipeline = Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])
        scores = cross_validate(
            pipeline, x_train, y_train, groups=training_groups,
            cv=StratifiedGroupKFold(folds, shuffle=True, random_state=42),
            scoring=("roc_auc", "average_precision", "accuracy", "f1", "recall", "precision"), error_score="raise",
        )
        cv_metrics.append({"Model": name, **{
            metric.removeprefix("test_"): float(values.mean())
            for metric, values in scores.items() if metric.startswith("test_")
        }})
        pipeline.fit(x_train, y_train)
        policy = select_policy(target.loc[validation_idx], pipeline.predict_proba(features.loc[validation_idx])[:, 1])
        x_test, y_test = features.loc[holdout_idx], target.loc[holdout_idx]
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        labels = pipeline.predict(x_test)
        key = name.lower()
        artifacts[key] = {"pipeline": pipeline, "risk_policy": policy}
        holdout_scores[key] = probabilities
        metrics.append({"Model": name, **{metric: fn(y_test, labels) for metric, fn in evaluation.items()},
                        "ROC AUC": roc_auc_score(y_test, probabilities), "PR AUC": average_precision_score(y_test, probabilities)})
    chosen = max(cv_metrics, key=lambda row: row["roc_auc"])["Model"].lower()
    records = frame.loc[holdout_idx, service.FEATURES].copy()
    records["dropout_probability"] = holdout_scores[chosen]
    records["risk_level"] = records["dropout_probability"].map(lambda p: band(p, artifacts[chosen]["risk_policy"]))
    records["prediction_model"] = chosen
    records["actual_dropout"] = target.loc[holdout_idx]
    output.mkdir(parents=True, exist_ok=True)
    for name, artifact in artifacts.items():
        joblib.dump(artifact, output / f"{name}.joblib")
    pd.DataFrame(metrics).to_csv(output / service.MODEL_METRICS_FILE, index=False)
    pd.DataFrame(cv_metrics).to_csv(output / service.CV_METRICS_FILE, index=False)
    records.to_csv(output / service.PREDICTIONS_FILE, index=False)
    if source.resolve() != (output / service.DATASET_FILE).resolve():
        frame.to_csv(output / service.DATASET_FILE, index=False)
    (output / "training_summary.json").write_text(json.dumps({
        "prediction_model": chosen, "train_records": len(train_idx), "holdout_records": len(holdout_idx),
        "risk_policies": {name: artifact["risk_policy"] for name, artifact in artifacts.items()},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=service.OUTPUT_DIR)
    args = parser.parse_args()
    train(args.dataset, args.output)

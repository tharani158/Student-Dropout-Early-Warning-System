"""Phase 5 & 6: Model Evaluation, Comparison Plots, and Artifact Persistence."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from ml.data_prep import (
    CATEGORICAL_FEATURES,
    DEFAULT_KAGGLE_RAW,
    DEFAULT_MAPPING_PATH,
    DEFAULT_UCI_EXP_DIR,
    RANDOM_SEED,
    build_feature_preprocessor,
)
from ml.train_models import DEFAULT_MODELS_DIR
from pipeline import integrate_datasets

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = BASE_DIR / "results"


def load_test_data(exp_dir: Path = DEFAULT_UCI_EXP_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Load the held-out raw test split and binary target."""
    X_test = pd.read_csv(exp_dir / "raw_X_test.csv", low_memory=False)
    for col in CATEGORICAL_FEATURES:
        if col in X_test.columns:
            X_test[col] = X_test[col].astype(str)
    y_test = pd.read_csv(exp_dir / "y_test.csv")["target_binary_dropout"].astype(int)
    return X_test, y_test


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    report_dict = classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["Graduate (0)", "Dropout (1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["Graduate (0)", "Dropout (1)"],
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_dropout": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_dropout": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1_dropout": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()},
        "class_wise": report_dict,
        "classification_report_text": report_text,
    }


def _plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], out_path: Path) -> None:
    plt.figure(figsize=(7, 5.5))
    for name, (fpr, tpr, auc_val) in curves.items():
        plt.plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Baseline (0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves — UCI Binary Dropout (End of Year 1)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    baseline_rate: float,
    out_path: Path,
) -> None:
    plt.figure(figsize=(7, 5.5))
    for name, (prec, rec, ap_val) in curves.items():
        plt.plot(rec, prec, lw=2, label=f"{name} (PR-AUC = {ap_val:.4f})")
    plt.axhline(baseline_rate, color="k", linestyle="--", lw=1, label=f"No-Skill Baseline ({baseline_rate:.4f})")
    plt.xlabel("Recall (Dropout)")
    plt.ylabel("Precision (Dropout)")
    plt.title("Precision-Recall Curves — UCI Binary Dropout (End of Year 1)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_confusion_matrices(cms: dict[str, list[list[int]]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(11, 4.5))
    if len(cms) == 1:
        axes = [axes]
    labels = ["Graduate (0)", "Dropout (1)"]
    for ax, (name, matrix) in zip(axes, cms.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _plot_model_comparison(comparison_df: pd.DataFrame, out_path: Path) -> None:
    metric_cols = ["accuracy", "precision_dropout", "recall_dropout", "f1_dropout", "roc_auc", "pr_auc"]
    melted = comparison_df.melt(id_vars="model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 5.5))
    ax = sns.barplot(data=melted, x="Metric", y="Score", hue="model", palette="Set2")
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Comparison — Logistic Regression vs KNN (UCI Binary, End of Year 1)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_models(
    exp_dir: Path = DEFAULT_UCI_EXP_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Evaluate saved Logistic Regression and KNN pipelines on the identical held-out test set."""
    X_test, y_test = load_test_data(exp_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_files = {
        "Logistic Regression": models_dir / "logistic_regression_uci_binary.joblib",
        "KNN": models_dir / "knn_uci_binary.joblib",
    }

    all_metrics: dict[str, Any] = {}
    roc_curves_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    pr_curves_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    cms_data: dict[str, list[list[int]]] = {}
    comparison_rows: list[dict[str, Any]] = []
    report_sections: list[str] = []

    for display_name, model_path in model_files.items():
        pipeline = joblib.load(model_path)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = compute_classification_metrics(y_test, y_pred, y_proba)
        all_metrics[display_name] = {k: v for k, v in metrics.items() if k != "classification_report_text"}

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_curves_data[display_name] = (fpr, tpr, metrics["roc_auc"])

        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_curves_data[display_name] = (prec, rec, metrics["pr_auc"])

        cms_data[display_name] = metrics["confusion_matrix"]["matrix"]
        comparison_rows.append({
            "model": display_name,
            "accuracy": metrics["accuracy"],
            "precision_dropout": metrics["precision_dropout"],
            "recall_dropout": metrics["recall_dropout"],
            "specificity": metrics["specificity"],
            "f1_dropout": metrics["f1_dropout"],
            "f1_macro": metrics["f1_macro"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
        })
        report_sections.append(f"=== {display_name} ===\n{metrics['classification_report_text']}\n")

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
    (results_dir / "evaluation_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    (results_dir / "classification_reports.txt").write_text("\n".join(report_sections), encoding="utf-8")

    _plot_roc_curves(roc_curves_data, results_dir / "roc_curves.png")
    _plot_pr_curves(pr_curves_data, float(y_test.mean()), results_dir / "precision_recall_curves.png")
    _plot_confusion_matrices(cms_data, results_dir / "confusion_matrices.png")
    _plot_model_comparison(comparison_df, results_dir / "model_comparison.png")

    dataset_summary = json.loads((exp_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    training_meta = json.loads((models_dir / "training_metadata.json").read_text(encoding="utf-8"))
    reproducibility = {
        "python_version": sys.version,
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "random_seed": RANDOM_SEED,
        "test_rows": int(len(X_test)),
        "test_target_counts": {str(k): int(v) for k, v in y_test.value_counts().to_dict().items()},
        "dataset_summary": dataset_summary,
        "training_metadata": training_meta,
    }
    (results_dir / "reproducibility_info.json").write_text(json.dumps(reproducibility, indent=2), encoding="utf-8")

    if persist_to_db:
        try:
            from ml.db import check_db_connection, get_session_factory, init_db
            from ml.db_service import get_active_model_version, save_evaluation_result

            if check_db_connection()["connected"]:
                init_db()
                Session = get_session_factory()
                with Session() as session:
                    for canonical, display in (("logistic_regression", "Logistic Regression"), ("knn", "KNN")):
                        mv = get_active_model_version(session, canonical)
                        if mv is not None and display in all_metrics:
                            save_evaluation_result(
                                session,
                                model_version_id=mv.id,
                                metrics=all_metrics[display],
                                test_rows=int(len(X_test)),
                            )
        except Exception:
            pass

    return all_metrics


def evaluate_kaggle_secondary(
    kaggle_csv: Path = DEFAULT_KAGGLE_RAW,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Separate secondary experiment on Kaggle Synthetic dataset (never combined with UCI)."""
    res = integrate_datasets(
        items=[{"path": str(kaggle_csv), "source": "kaggle_synthetic"}],
        mapping_path=mapping_path,
        target_mode="binary_dropout",
    )
    df = res["data"]
    y = df["target_binary_dropout"].astype(int)
    num_cols = ["age", "overall_academic_score", "latest_semester_score", "score_trend", "engagement_rate"]
    cat_cols = ["gender", "scholarship", "parental_education"]
    ind_cols = [c for c in df.columns if c.endswith("__missing")]
    for c in cat_cols:
        df[c] = df[c].astype(str)
    X = df[num_cols + cat_cols + ind_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

    lr_pipe = Pipeline([
        ("preprocessor", build_feature_preprocessor(num_cols, cat_cols, ind_cols)),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ])
    knn_pipe = Pipeline([
        ("preprocessor", build_feature_preprocessor(num_cols, cat_cols, ind_cols)),
        ("classifier", KNeighborsClassifier(n_neighbors=15, weights="distance")),
    ])

    secondary_metrics: dict[str, Any] = {
        "dataset": "Kaggle Synthetic (Secondary Experiment, Separate from UCI)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": {},
    }
    for name, pipe in [("Logistic Regression", lr_pipe), ("KNN", knn_pipe)]:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        m = compute_classification_metrics(y_test, y_pred, y_proba)
        secondary_metrics["models"][name] = {k: v for k, v in m.items() if k != "classification_report_text"}

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "kaggle_secondary_metrics.json").write_text(
        json.dumps(secondary_metrics, indent=2), encoding="utf-8"
    )
    return secondary_metrics


if __name__ == "__main__":
    metrics = evaluate_models()
    print("UCI Binary Held-Out Test Metrics:")
    print(json.dumps(metrics, indent=2))
    secondary = evaluate_kaggle_secondary()
    print("\nKaggle Secondary Experiment Metrics:")
    print(json.dumps(secondary, indent=2))


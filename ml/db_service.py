"""Database persistence and synchronization service for EduGuard Member 3."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from ml.db_models import EvaluationResult, ModelVersion, PredictionRecord

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"


def register_model_version(
    session: Session,
    *,
    version_tag: str,
    model_name: str,
    artifact_path: str,
    hyperparameters: dict[str, Any],
    cv_roc_auc: float | None,
    train_rows: int,
    random_seed: int = 42,
    dataset_name: str = "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)",
    prediction_timeframe: str = "End of Year 1",
    activate: bool = True,
) -> ModelVersion:
    """Register a model version idempotently; optionally mark it active for its model_name."""
    existing = session.scalar(select(ModelVersion).where(ModelVersion.version_tag == version_tag))
    if existing is not None:
        return existing

    if activate:
        session.execute(
            update(ModelVersion)
            .where(ModelVersion.model_name == model_name, ModelVersion.is_active.is_(True))
            .values(is_active=False)
        )

    record = ModelVersion(
        version_tag=version_tag,
        model_name=model_name,
        prediction_timeframe=prediction_timeframe,
        dataset_name=dataset_name,
        artifact_path=artifact_path,
        hyperparameters=hyperparameters,
        cv_roc_auc=cv_roc_auc,
        random_seed=random_seed,
        train_rows=train_rows,
        is_active=activate,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def save_evaluation_result(
    session: Session,
    *,
    model_version_id: int,
    metrics: dict[str, Any],
    test_rows: int = 726,
) -> EvaluationResult:
    """Persist held-out evaluation metrics and confusion matrix for a model version (idempotent per version)."""
    existing = session.scalar(
        select(EvaluationResult).where(EvaluationResult.model_version_id == model_version_id)
    )
    if existing is not None:
        return existing

    cm = metrics.get("confusion_matrix", {})
    record = EvaluationResult(
        model_version_id=model_version_id,
        test_rows=test_rows,
        accuracy=float(metrics["accuracy"]),
        precision_dropout=float(metrics["precision_dropout"]),
        recall_dropout=float(metrics["recall_dropout"]),
        specificity=float(metrics["specificity"]),
        f1_dropout=float(metrics["f1_dropout"]),
        f1_macro=float(metrics["f1_macro"]),
        roc_auc=float(metrics["roc_auc"]),
        pr_auc=float(metrics["pr_auc"]),
        tn=int(cm["tn"]),
        fp=int(cm["fp"]),
        fn=int(cm["fn"]),
        tp=int(cm["tp"]),
        class_wise_metrics=metrics.get("class_wise"),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def save_prediction_record(
    session: Session,
    *,
    input_features: dict[str, Any],
    prediction: dict[str, Any],
    model_version_id: int | None = None,
) -> PredictionRecord:
    """Persist a single student dropout prediction to PostgreSQL."""
    if model_version_id is None:
        mv = session.scalar(
            select(ModelVersion).where(ModelVersion.version_tag == prediction["model_version"])
        )
        if mv is None:
            mv = get_active_model_version(session, prediction["model_used"])
        model_version_id = mv.id if mv is not None else None

    record = PredictionRecord(
        model_version_id=model_version_id,
        model_name=str(prediction["model_used"]),
        model_version_tag=str(prediction["model_version"]),
        input_features=input_features,
        predicted_class=int(prediction["predicted_class"]),
        predicted_label=str(prediction["predicted_label"]),
        dropout_probability=float(prediction["dropout_probability"]),
        graduate_probability=float(prediction["graduate_probability"]),
        risk_level=str(prediction["risk_level"]),
        prediction_timeframe=str(prediction.get("prediction_timeframe", "End of Year 1")),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_active_model_version(session: Session, model_name: str) -> ModelVersion | None:
    return session.scalar(
        select(ModelVersion)
        .where(ModelVersion.model_name == model_name, ModelVersion.is_active.is_(True))
        .order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
    )


def list_model_versions(session: Session, model_name: str | None = None) -> list[ModelVersion]:
    stmt = select(ModelVersion).order_by(ModelVersion.created_at.desc(), ModelVersion.id.desc())
    if model_name:
        stmt = stmt.where(ModelVersion.model_name == model_name)
    return list(session.scalars(stmt).all())


def get_active_evaluations(session: Session) -> dict[str, dict[str, Any]]:
    """Return latest persisted evaluation metrics keyed by display name ('Logistic Regression', 'KNN')."""
    display_map = {"logistic_regression": "Logistic Regression", "knn": "KNN"}
    out: dict[str, dict[str, Any]] = {}
    for canonical, display in display_map.items():
        mv = get_active_model_version(session, canonical)
        if mv is None:
            continue
        ev = session.scalar(
            select(EvaluationResult)
            .where(EvaluationResult.model_version_id == mv.id)
            .order_by(EvaluationResult.evaluated_at.desc(), EvaluationResult.id.desc())
        )
        if ev is None:
            continue
        out[display] = {
            "model_version": mv.version_tag,
            "accuracy": round(ev.accuracy, 4),
            "precision_dropout": round(ev.precision_dropout, 4),
            "recall_dropout": round(ev.recall_dropout, 4),
            "specificity": round(ev.specificity, 4),
            "f1_dropout": round(ev.f1_dropout, 4),
            "f1_macro": round(ev.f1_macro, 4),
            "roc_auc": round(ev.roc_auc, 4),
            "pr_auc": round(ev.pr_auc, 4),
            "confusion_matrix": {
                "tn": ev.tn,
                "fp": ev.fp,
                "fn": ev.fn,
                "tp": ev.tp,
                "matrix": [[ev.tn, ev.fp], [ev.fn, ev.tp]],
            },
            "class_wise": ev.class_wise_metrics,
            "evaluated_at": ev.evaluated_at.isoformat(),
        }
    return out


def list_predictions(
    session: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    model_name: str | None = None,
    risk_level: str | None = None,
) -> tuple[int, list[PredictionRecord]]:
    """Return (total_count, page_records) filtered by model_name and/or risk_level."""
    base_stmt = select(PredictionRecord)
    count_stmt = select(func.count(PredictionRecord.id))
    if model_name:
        base_stmt = base_stmt.where(PredictionRecord.model_name == model_name)
        count_stmt = count_stmt.where(PredictionRecord.model_name == model_name)
    if risk_level:
        base_stmt = base_stmt.where(PredictionRecord.risk_level == risk_level)
        count_stmt = count_stmt.where(PredictionRecord.risk_level == risk_level)

    total = int(session.scalar(count_stmt) or 0)
    rows = list(
        session.scalars(
            base_stmt.order_by(PredictionRecord.created_at.desc(), PredictionRecord.id.desc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return total, rows


def get_prediction_by_id(session: Session, prediction_id: int) -> PredictionRecord | None:
    return session.scalar(select(PredictionRecord).where(PredictionRecord.id == prediction_id))


def sync_existing_artifacts_to_db(
    session: Session,
    models_dir: Path = DEFAULT_MODELS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Idempotently register existing trained models and evaluation JSON into PostgreSQL without retraining."""
    meta_path = models_dir / "training_metadata.json"
    metrics_path = results_dir / "evaluation_metrics.json"
    if not meta_path.is_file():
        return {"synced_models": 0, "synced_evaluations": 0}

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    eval_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}

    synced_models = 0
    synced_evals = 0
    display_map = {"logistic_regression": "Logistic Regression", "knn": "KNN"}

    for canonical_name, display_name in display_map.items():
        m_info = meta.get("models", {}).get(canonical_name)
        if not m_info:
            continue
        default_tag = "lr-uci-v1.0.0" if canonical_name == "logistic_regression" else "knn-uci-v1.0.0"
        version_tag = m_info.get("version_tag") or default_tag

        existed_mv = session.scalar(select(ModelVersion).where(ModelVersion.version_tag == version_tag))
        mv = register_model_version(
            session,
            version_tag=version_tag,
            model_name=canonical_name,
            artifact_path=str(m_info.get("path", "")),
            hyperparameters=m_info.get("best_params", {}),
            cv_roc_auc=m_info.get("best_cv_roc_auc"),
            train_rows=int(meta.get("train_rows", 2904)),
            random_seed=int(meta.get("random_seed", 42)),
            dataset_name=str(meta.get("dataset", "UCI Student Dropout (Binary: Dropout=1, Graduate=0, Enrolled=excluded)")),
            prediction_timeframe=str(meta.get("prediction_timeframe", "End of Year 1")),
            activate=True,
        )
        if existed_mv is None:
            synced_models += 1

        if display_name in eval_data:
            existed_ev = session.scalar(
                select(EvaluationResult).where(EvaluationResult.model_version_id == mv.id)
            )
            cm = eval_data[display_name].get("confusion_matrix", {})
            test_rows = int(cm.get("tn", 0) + cm.get("fp", 0) + cm.get("fn", 0) + cm.get("tp", 0)) or 726
            save_evaluation_result(
                session,
                model_version_id=mv.id,
                metrics=eval_data[display_name],
                test_rows=test_rows,
            )
            if existed_ev is None:
                synced_evals += 1

    return {"synced_models": synced_models, "synced_evaluations": synced_evals}

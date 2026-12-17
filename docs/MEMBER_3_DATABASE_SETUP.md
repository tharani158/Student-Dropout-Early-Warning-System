# Member 3 PostgreSQL Database Setup

## Overview
Member 3 uses **PostgreSQL 18** with **SQLAlchemy 2.x** and **psycopg 3** (`ml/db.py`, `ml/db_models.py`, `ml/db_service.py`) to persist model versions, held-out evaluation results, and student dropout predictions.

## Configuration
1. Copy `.env.example` to `.env` (never commit `.env` to Git):
   ```dotenv
   DATABASE_URL=postgresql+psycopg://eduguard_user:CHANGE_ME@localhost:5432/eduguard
   ML_ADMIN_TOKEN=
   ```
2. `ml/db.py` loads `.env` automatically using `python-dotenv`, normalizes `postgresql://` to `postgresql+psycopg://`, and safely URL-encodes special characters (such as `@`) in passwords.

## Database Tables (`ml/db_models.py`)
1. **`model_versions`**: Stores `version_tag` (unique), `model_name`, `prediction_timeframe`, `dataset_name`, `artifact_path`, `hyperparameters` (JSON), `cv_roc_auc`, `random_seed`, `train_rows`, `is_active`, and `created_at`.
2. **`evaluation_results`**: Stores `model_version_id` (FK -> `model_versions.id`), `test_rows`, `accuracy`, `precision_dropout`, `recall_dropout`, `specificity`, `f1_dropout`, `f1_macro`, `roc_auc`, `pr_auc`, `tn`, `fp`, `fn`, `tp`, `class_wise_metrics` (JSON), and `evaluated_at`.
3. **`prediction_records`**: Stores `model_version_id` (FK -> `model_versions.id`), `model_name`, `model_version_tag`, `input_features` (JSON), `predicted_class`, `predicted_label`, `dropout_probability`, `graduate_probability`, `risk_level`, `prediction_timeframe`, and `created_at`.

## Initialization & Backfill
On FastAPI startup (`main.py` lifespan), `init_db()` creates any missing tables and `sync_existing_artifacts_to_db()` idempotently registers existing trained models (`lr-uci-v1.0.0`, `knn-uci-v1.0.0`) and evaluation metrics without retraining or duplicating rows.

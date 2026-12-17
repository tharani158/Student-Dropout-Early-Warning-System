# Member 3 Model Versioning & Controlled Training

## Model Version Tracking
- Every training run (`ml/train_models.py`) generates unique version tags for both models (e.g., `lr-uci-v1.0.0`, `knn-uci-v1.0.0`, or timestamped `lr-uci-vYYYYMMDD-HHMMSS`).
- Versioned artifacts are saved under `models/versions/{version_tag}.joblib`, and the active aliases (`models/logistic_regression_uci_binary.joblib`, `models/knn_uci_binary.joblib`) are updated atomically via temporary file + `os.replace()` so live predictions are never corrupted.
- Old versions are preserved in `model_versions` with `is_active=False`, while the latest version is marked `is_active=True`.
- `GET /api/ml/models` exposes active versions and full version history from PostgreSQL.

## Controlled Training Endpoints (`ml/api.py`)
- **`POST /api/ml/train`**: Starts a background retraining + evaluation job using FastAPI `BackgroundTasks`.
  - Protected by an in-process `threading.Lock` (returns **HTTP 409 Conflict** if another training job is already running).
  - Protected by `ML_ADMIN_TOKEN` via `X-Admin-Token` header when configured in `.env` (returns **HTTP 401** if missing/invalid).
- **`GET /api/ml/train/status`**: Returns `{ status, started_at, completed_at, error, generated_versions }`.

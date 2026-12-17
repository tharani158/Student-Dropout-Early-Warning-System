# Member 3 Prediction History Workflow

## Backend Endpoints (`ml/api.py`)
- **`POST /api/ml/predict`**: Validates student input via Pydantic, runs the selected fitted pipeline (`logistic_regression` or `knn`), assigns a provisional `risk_level`, persists the record to PostgreSQL `prediction_records`, and returns `prediction_id`, `model_version`, `predicted_class`, `predicted_label`, `dropout_probability`, `graduate_probability`, `risk_level`, `prediction_timeframe`, and `created_at`.
- **`GET /api/ml/predictions`**: Returns paginated prediction history (`limit` 1–100, `offset` >= 0) with optional filters `model_name` (`logistic_regression` | `knn`) and `risk_level` (`Low Risk` | `Medium Risk` | `High Risk`).
- **`GET /api/ml/predictions/{prediction_id}`**: Returns a single persisted prediction record including `input_features`, or `404` if not found.

## Frontend (`static/index.html`, `static/app.js`)
- Navigate to **Prediction history** in the sidebar (`#history`).
- Displays: **Prediction ID**, **Model Name**, **Model Version**, **Predicted Result**, **Dropout Probability**, **Risk Level** badge, and **Prediction Date**.
- Supports filtering by **Model** and **Risk level**, **Refresh**, **Previous / Next** pagination, and loading/empty/error states.

# Member 4 Analytics

The team app serves the dashboard at `/analytics` and the OpenAPI interface at `/docs`. Run the commands below from the repository root with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m member4_analytics.train path\to\combined_feature_engineered.csv
.\.venv\Scripts\python -m uvicorn main:app
```

Open `http://127.0.0.1:8000/analytics`. Training accepts the team's combined feature-engineering export or a canonical CSV with the seven features, `target`, and `data_source`. It writes the model pipelines, evaluation tables, validation-derived cutoffs and holdout predictions to `student_dropout_project_outputs/`. Set `MEMBER4_DATA_DIR` to use another artifact directory and restart the app after replacing artifacts. To train into a specific directory, use `--output` and point the app to the same location. Load Joblib files only from trusted project sources.

## Code and methods

| Code | What it does |
| --- | --- |
| `train.py` | Maps the team's feature export into the analytics schema. Uses grouped and stratified splits targeting 60% training, 20% threshold validation, and 20% holdout. Identical normalized feature vectors stay together in splits and cross-validation folds. The pipeline fits median imputation and one-hot encoding within each training fold. XGBoost and LightGBM are compared using training cross-validation and evaluated on the same holdout. The risk table uses the model selected by cross-validated ROC AUC. “PR AUC” is average precision. |
| `risk.py` | Selects two ordered cutoffs using validation F2 at the lower cutoff and F0.5 at the upper cutoff. The bands use the label names used by Member 3. Each fitted model carries its own cutoffs and validation precision and recall. Member 3's provisional numeric cutoffs apply to their policy. |
| `analytics_service.py` | Loads summary and evaluation artifacts. For clustering and PCA it imputes, one-hot encodes, and standardizes seven student features. The fitting matrix excludes source and target. A reproducible sample of up to 3,000 rows is used for K-Means, Ward, and Gaussian mixtures. The highest sampled K-Means silhouette selects the common cluster count from 2–6 where feasible. Cluster profiles include known-outcome dropout rates, size, academics, engagement, source composition, and adjusted Rand compared with known outcomes. PCA returns two components and up to 650 plotting coordinates. |
| `analytics_service.py` | Returns tree feature importance per model. Individual SHAP explains the selected pipeline's score using its transformed inputs and raw output margin. Reports aggregate mean absolute SHAP over up to 100 sampled holdout rows per model. The feature-importance endpoint labels the mutual-information fallback when no compatible tree model is available. |
| `main.py`, `charts.py` | Serve the analytics API and JSON, CSV, and SVG downloads. Report data includes model evaluation, cluster profiles, PCA variance, feature importance, and aggregate SHAP. |
| `storage.py` | Persists aggregate JSON reports to PostgreSQL. Identical snapshots share a fingerprint, so multiple download formats can reuse the same stored result. |

The pooled holdout estimates performance on this dataset mixture. The combined export preserves its supplied binary outcome definition, including UCI's non-dropout category. Semester features describe measurements available after enrollment, so this experiment does not establish pre-enrollment prediction performance. Clustering and SHAP describe observed associations and model behavior. The threshold experiment does not establish operational intervention thresholds.

## API and PostgreSQL

Under `/api/analytics`, the read routes are `/summary`, `/quality`, `/model-comparison`, `/clusters`, `/pca`, `/feature-importance`, and `/predictions`. Use `/explain/0?model=xgboost` or `model=lightgbm` for an individual explanation. Use `/report?format=json`, `csv`, or `svg` for downloads.

Set `MEMBER4_DATABASE_URL` to a PostgreSQL connection string before starting the server. Its database role needs permission to create and insert into `member4_analytics_snapshots`. Each report request stores the aggregate snapshot and returns `X-Analytics-Persisted: true`. In file-only mode the header is `false`.

## Tests

```powershell
.\.venv\Scripts\python -m pip install httpx
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The analytics tests train both models on a temporary fixture and check clustering, PCA, prediction and SHAP consistency, risk-band boundaries, report downloads, and the handoff to snapshot storage.

See [Member 4 analytics results](../docs/member4_analytics_results.md) for the holdout, clustering, PCA, and SHAP interpretation used in the final report.

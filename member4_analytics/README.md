# Member 4 Analytics Module

This module provides CSV upload, descriptive analytics, three-model holdout evaluation, clustering, PCA, feature analysis, and report export inside the existing project.

## Run the dashboard

From the repository folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/analytics`. The existing dataset-management page remains at `/`. API documentation is at `http://127.0.0.1:8000/docs`.

Open **Analytics & reports**, choose **Choose CSV**, select a prepared combined project CSV or a raw Kaggle/UCI student CSV, and click **Upload and analyze**. The page recognizes the project datasets' standard headers, maps them to the analytics feature set, evaluates Logistic Regression, KNN, and Decision Tree on a stratified 80/20 holdout, and refreshes the analytics tabs. Uploads are held in memory for the running server; upload again after restarting it. Files must be CSV and no larger than 20 MB. UCI `Enrolled` labels remain unresolved and are excluded from binary model evaluation.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/analytics/health` | Service status |
| GET | `/api/analytics/state` | Current upload status |
| POST | `/api/analytics/upload` | Upload and analyze a CSV using multipart field `file` |
| GET | `/api/analytics/summary` | Record counts, dropout rate, source/risk/class distributions, and quality counts |
| GET | `/api/analytics/quality` | Per-column missingness, data types, unique values, and duplicate rows |
| GET | `/api/analytics/model-comparison` | Holdout metrics for the three models trained on the active upload |
| GET | `/api/analytics/clusters` | Cluster-count sweep plus K-Means, Ward hierarchical, and Gaussian mixture profiles with silhouette, Davies-Bouldin, and adjusted Rand diagnostics |
| GET | `/api/analytics/pca` | Two-component PCA coordinates and explained variance |
| GET | `/api/analytics/feature-importance` | Exploratory mutual-information associations for the active upload |
| GET | `/api/analytics/predictions?limit=100` | Risk records for the table and individual explanation selection |
| GET | `/api/analytics/explain/{record_id}?model=best` | Student features and holdout score; uploaded models do not yet expose individual SHAP values |
| GET | `/api/analytics/report?format=json` | Download report as JSON (`csv` is also supported) |

## Analysis notes

- Uploaded datasets are normalized into the module's seven shared features. The original upload is not modified.
- Model comparison is a stratified 80/20 holdout evaluation of Logistic Regression, KNN, and Decision Tree. It is recalculated for each upload and does not reuse the old output-folder metrics.
- Categorical values are normalized for display and unsupervised feature encoding: the UCI binary codes become `0 = Female`, `1 = Male`, `0 = No scholarship`, and `1 = Yes scholarship`, matching the dataset value definitions. The original CSV files remain unchanged.
- Clustering and PCA use the declared seven student features. `target`, `data_source`, and the pre-existing `cluster` column are excluded from the fit inputs. Source and target are attached only after clustering so cluster composition can be compared with recorded outcomes. Candidate cluster counts from 2 through 6 are scored with inertia, silhouette, and Davies-Bouldin; the highest-silhouette count is then shared across the three algorithms. Algorithm diagnostics also include adjusted Rand against the recorded target.
- Clustering uses a reproducible sample of at most 3,000 rows because Ward hierarchical clustering has quadratic memory/time behavior. PCA coordinates are sampled to at most 650 points for the dashboard.
- A cluster's observed dropout rate is descriptive. It is not a causal explanation or validated intervention threshold.
- The upload workflow reports mutual-information feature associations. It does not claim these associations are causal or individual SHAP explanations.
- Risk bands shown for the holdout are relative thirds of the predicted scores, for exploration only. They are not validated intervention thresholds.
- The router is mounted into the team's existing FastAPI application. The analytics page is available at `/analytics`, with a link in the dataset-management navigation.

## Folder contents

- `analytics_service.py`: CSV normalization, summaries, holdout model evaluation, clustering, PCA, feature importance, explanations, and report serialization.
- `main.py`: FastAPI endpoints and static dashboard serving.
- `static/`: responsive dashboard for overview, model comparison, clusters, PCA, explanations, and report downloads.

# Member 3 Final Evaluation Guide — EduGuard

## 1. My Individual Role
I am **Member 3**, responsible for **Dropout Prediction and Supervised Machine Learning**:
- Preparing the binary classification dataset from the harmonized UCI pipeline (`ml/data_prep.py`).
- Implementing, tuning, and saving **Logistic Regression** and **K-Nearest Neighbours (KNN)** pipelines (`ml/train_models.py`).
- Evaluating and comparing both models with imbalance-aware metrics and plots (`ml/evaluate.py`).
- Building the validated student prediction function (`ml/predict.py`), FastAPI ML endpoints (`ml/api.py`), and prediction/evaluation UI (`static/index.html`, `static/app.js`).

**Prediction Timeframe:** **End of Year 1** (predicting whether a student will drop out after completing Year 1).

---

## 2. Complete ML Workflow
1. **Data Ingestion & Mapping (`pipeline.py`, `config/feature_mapping.json`):** Loads raw UCI data and maps columns into harmonized concepts.
2. **Binary Target Filtering (`ml/data_prep.py`):** Maps `Dropout -> 1`, `Graduate -> 0`, and excludes `Enrolled` (`<NA>`).
3. **Stratified Train/Test Split (`ml/data_prep.py`):** Splits `3,630` records into `80%` train (`2,904`) and `20%` held-out test (`726`) using `random_state=42`.
4. **Preprocessing Inside Pipeline (`ml/data_prep.py`):** Fits median imputation + `StandardScaler` on numeric features and mode imputation + `OneHotEncoder` on categorical features **only on training folds**.
5. **Model Training & Tuning (`ml/train_models.py`):** Runs 5-fold `StratifiedKFold` `GridSearchCV` optimizing `roc_auc` for both Logistic Regression and KNN, then saves complete `.joblib` pipelines.
6. **Evaluation (`ml/evaluate.py`):** Evaluates both saved pipelines on the exact same `726` held-out test rows and generates JSON/CSV reports and PNG plots.
7. **Serving & UI (`ml/predict.py`, `ml/api.py`, `main.py`, `static/`):** Loads saved pipelines once (cached) to serve predictions and metrics via FastAPI and the web dashboard.

---

## 3. Dataset Explanation
- **Primary Dataset:** UCI Student Dropout Dataset (`data/raw/student_dropout_dataset_cleaned.csv`), `4,424` rows, `37` columns, `0` missing values, `0` duplicates.
  - `Graduate`: `2,209`
  - `Dropout`: `1,421`
  - `Enrolled`: `794`
- **Secondary Dataset (Kept Separate):** Kaggle Synthetic Dataset (`data/raw/kaggle_synthetic.csv`), `10,000` rows, `19` columns (`0`: `7,646`, `1`: `2,354`). Not merged with UCI because schemas, grading scales (0–20 vs 0–4), and feature definitions differ.

---

## 4. Target Mapping
- `Dropout` -> `1` (positive class, at-risk)
- `Graduate` -> `0` (negative class, retained/completed)
- `Enrolled` -> `null` (`<NA>`, excluded from binary training because their final outcome is not yet known).
- Final binary dataset size: **3,630 rows** (`2,209` Graduate, `1,421` Dropout).

---

## 5. Feature Engineering (10 Raw Features -> 40 Encoded Features)
- **Numeric (5):**
  - `age`: Age at enrollment.
  - `overall_academic_score`: Mean of 1st and 2nd semester grades.
  - `latest_semester_score`: 2nd semester grade.
  - `score_trend`: 2nd semester grade minus 1st semester grade.
  - `engagement_rate`: `1 - (2nd sem units without evaluations / 2nd sem units enrolled)`. *Note: This is an evaluation-participation proxy, not physical class attendance.*
- **Categorical (4):**
  - `gender`: UCI code (`0`, `1`).
  - `scholarship`: Scholarship holder (`0`, `1`).
  - `parental_education`: Derived via `max(Mother's qualification, Father's qualification)` in `config/feature_mapping.json`. *Caveat: UCI qualification codes (1–44) are non-monotonic IDs, so we treat this as a nominal categorical variable via `OneHotEncoder` rather than a continuous number.*
  - `financial_stress_flag`: `1` if `Debtor == 1` or `Tuition fees up to date == 0`, else `0`.
- **Indicator (1):**
  - `engagement_rate__missing`: Binary flag added when `engagement_rate` is `NaN` (e.g., 0 enrolled units).

---

## 6. Data Preprocessing
- **Numeric Pipeline:** `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler()`. Scaling is essential for KNN (distance calculations) and Logistic Regression (regularization & convergence).
- **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Leakage Prevention:** Preprocessing is inside the scikit-learn `Pipeline`, so during both the 80/20 split and 5-fold CV, imputers, scalers, and encoders are fitted **only on training rows**.

---

## 7. Train/Test Split
- **Method:** `train_test_split(..., test_size=0.2, random_state=42, stratify=y)`
- **Training set:** `2,904` rows (`Graduate`: `1,767`, `Dropout`: `1,137`)
- **Test set:** `726` rows (`Graduate`: `442`, `Dropout`: `284`)
- Both Logistic Regression and KNN use the exact same training and testing rows (`raw_X_train.csv` and `raw_X_test.csv`).

---

## 8. Logistic Regression Explanation
Logistic Regression is a linear binary classifier that models the log-odds of dropout as a weighted sum of input features and applies the sigmoid function to output a probability between `0` and `1`. It is fast, interpretable, and well-suited for tabular early-warning baselines.

---

## 9. KNN Explanation
K-Nearest Neighbours (KNN) is a non-parametric, instance-based classifier. For a new student, it computes the distance (e.g., Manhattan or Euclidean) to the `K` closest students in the scaled training feature space and predicts dropout probability from the class proportions among those `K` neighbours.

---

## 10. Hyperparameter Tuning
Both models were tuned using **5-fold `StratifiedKFold` `GridSearchCV`** (`random_state=42`) on the `2,904` training rows, optimizing **ROC-AUC**:
- **Logistic Regression grid:** `C in [0.01, 0.1, 1.0, 10.0]`, `class_weight in ["balanced", None]`, `solver=["lbfgs"]`.
- **KNN grid:** `n_neighbors in [3, 5, 7, 9, 11, 15, 21, 31]`, `weights in ["uniform", "distance"]`, `metric in ["euclidean", "manhattan"]`.

---

## 11. Selected Hyperparameters
- **Logistic Regression:** `C = 0.1`, `class_weight = None`, `solver = "lbfgs"` (5-fold CV ROC-AUC = `0.9052`)
- **KNN:** `n_neighbors = 31`, `weights = "uniform"`, `metric = "manhattan"` (5-fold CV ROC-AUC = `0.8997`)

---

## 12. Confusion Matrix Explanation
- **True Negative (TN):** Actual Graduate, predicted Graduate.
- **False Positive (FP):** Actual Graduate, predicted Dropout (false alarm).
- **False Negative (FN):** Actual Dropout, predicted Graduate (missed at-risk student — costly in early warning).
- **True Positive (TP):** Actual Dropout, predicted Dropout.

Actual held-out test (`n = 726`):
- **Logistic Regression:** `TN = 415, FP = 27, FN = 72, TP = 212`
- **KNN:** `TN = 422, FP = 20, FN = 81, TP = 203`

---

## 13. Accuracy, Precision, Recall, Specificity, F1-Score
- **Accuracy:** Overall correct predictions `(TP + TN) / Total`.
- **Precision (Dropout):** Out of predicted dropouts, how many actually dropped out `TP / (TP + FP)`.
- **Recall (Dropout / Sensitivity):** Out of actual dropouts, how many were caught `TP / (TP + FN)`.
- **Specificity:** Out of actual graduates, how many were correctly classified `TN / (TN + FP)`.
- **F1-Score:** Harmonic mean of Precision and Recall.

---

## 14. ROC-AUC and PR-AUC
- **ROC-AUC:** Measures ranking quality across all thresholds (True Positive Rate vs False Positive Rate).
- **PR-AUC:** Measures Precision vs Recall across all thresholds; especially informative when the positive class (`Dropout`, ~39.1% here) is the minority class.

---

## 15. Final Model Comparison (UCI Held-Out Test, `n = 726`)

| Metric | Logistic Regression | KNN |
|---|---:|---:|
| Accuracy | `0.8636` | `0.8609` |
| Precision (Dropout) | `0.8870` | `0.9103` |
| Recall (Dropout) | `0.7465` | `0.7148` |
| Specificity | `0.9389` | `0.9548` |
| F1 (Dropout) | `0.8107` | `0.8008` |
| Macro F1 | `0.8521` | `0.8470` |
| ROC-AUC | `0.9329` | `0.9269` |
| PR-AUC | `0.9215` | `0.9112` |

**Which model is better for early warning?**
**Logistic Regression** is slightly more suitable for EduGuard's early-warning objective because it achieves higher **Recall (`0.7465` vs `0.7148`)**, **F1 (`0.8107` vs `0.8008`)**, **ROC-AUC (`0.9329` vs `0.9269`)**, and **PR-AUC (`0.9215` vs `0.9112`)**—catching 9 more actual dropout students on the test set (`212` vs `203`) while remaining fast and interpretable. KNN has slightly higher Precision (`0.9103` vs `0.8870`) and Specificity (`0.9548` vs `0.9389`), meaning fewer false alarms, at the cost of missing more at-risk students.

---

## 16. Saved Model Explanation
Both models are saved as complete scikit-learn `Pipeline` objects in `models/`:
- `models/logistic_regression_uci_binary.joblib`
- `models/knn_uci_binary.joblib`

Each `.joblib` file contains both the fitted `ColumnTransformer` preprocessor and the fitted classifier, guaranteeing identical preprocessing during inference.

---

## 17. Prediction Workflow
1. Client sends student features + `model_name` (`logistic_regression` or `knn`) to `predict_student_dropout()` (or `POST /api/ml/predict`).
2. Inputs are validated (required fields, finite numeric values, non-empty categorical codes).
3. The cached `.joblib` pipeline transforms the record and calls `predict_proba()` and `predict()`.
4. Returns `predicted_class`, `predicted_label`, `dropout_probability`, and `graduate_probability` summing to `1.0`.

---

## 18. Backend API Usage & Sample Requests/Responses
- `GET /api/ml/models` — Active model versions, hyperparameters, and version history from PostgreSQL.
- `GET /api/ml/metrics` — Persisted evaluation metrics from PostgreSQL (or JSON fallback), confusion matrices, and plot URLs.
- `POST /api/ml/predict` — Live student prediction returning `prediction_id`, `model_version`, `predicted_class`, `predicted_label`, `dropout_probability`, `graduate_probability`, and provisional `risk_level` (`Low Risk` / `Medium Risk` / `High Risk`), persisted to PostgreSQL.
- `GET /api/ml/predictions` — Paginated prediction history (`limit`, `offset`, `model_name`, `risk_level`).
- `GET /api/ml/predictions/{prediction_id}` — Single prediction record detail.
- `POST /api/ml/train` & `GET /api/ml/train/status` — Controlled background retraining with concurrency lock (`409 Conflict` if already running) and optional `X-Admin-Token`.
- `GET /api/ml/plots/{filename}` — Evaluation charts (`roc_curves.png`, `precision_recall_curves.png`, `confusion_matrices.png`, `model_comparison.png`).

Sample `POST /api/ml/predict` request:
```json
{
  "model_name": "logistic_regression",
  "age": 20,
  "gender": 1,
  "scholarship": 0,
  "parental_education": 3,
  "overall_academic_score": 12.5,
  "latest_semester_score": 11.8,
  "score_trend": -0.7,
  "engagement_rate": 0.75,
  "financial_stress_flag": 1
}
```

---

## 19. Testing Results
Verified with `python -m unittest discover -s tests -v`:
- `tests/test_pipeline.py` (9 tests) + `tests/test_ml_models.py` (6 tests including FastAPI endpoint tests) — all passing.

---

## 20. Limitations & Future Improvements
1. **Temporal timestamp of `financial_stress_flag`:** UCI documentation does not specify the exact intra-year update date for `Debtor` and `Tuition fees up to date`; assumed available by End of Year 1.
2. **Threshold tuning:** Default 0.50 threshold gives 74.65% recall for Logistic Regression; lowering the decision threshold on validation folds could increase recall if the university prefers fewer missed dropouts over fewer false alarms.
3. **`parental_education` encoding:** Uses `max()` of non-monotonic UCI codes in `feature_mapping.json`; treated as nominal categorical in our pipeline, but mapping raw codes to true ISCED education levels would be cleaner in future work.
4. **Provisional risk thresholds:** `Low Risk` (`< 0.35`), `Medium Risk` (`0.35` to `< 0.65`), and `High Risk` (`>= 0.65`) are provisional operational bands coordinated with Member 4, not scientifically calibrated thresholds.

---

## 21. Likely Evaluator Questions & Simple Viva Answers

1. **Why did you exclude `Enrolled` students from binary training?**
   Because `Enrolled` students are still studying—we do not know yet whether they will graduate or drop out. Treating them as `Graduate` would add wrong labels to the model.

2. **How did you prevent data leakage?**
   We split the data first (80% train, 20% test) and put all imputation, scaling, and one-hot encoding inside a scikit-learn `Pipeline`. The preprocessor is fitted only on training data, never on test data.

3. **Why is feature scaling important for KNN?**
   KNN measures distance between points. Without `StandardScaler`, features with larger numbers (like `age` up to 70 or `grade` up to 20) would dominate smaller features (like `engagement_rate` from 0 to 1).

4. **Why didn't you merge UCI and Kaggle datasets?**
   They have different columns, different grading scales (0–20 vs 0–4), and different feature meanings. Merging them blindly would distort the model, so we kept UCI as primary and Kaggle as a separate secondary experiment.

5. **Why is Recall important here, and which model performed better?**
   Missing a student who is going to drop out (False Negative) means we fail to help them in time. Logistic Regression achieved higher Recall (`0.7465` vs `0.7148`) and higher ROC-AUC (`0.9329` vs `0.9269`), so it is slightly better for early warning.

6. **How did you handle integer-coded categorical columns like `gender` and `parental_education`?**
   We explicitly listed them as categorical features and used `OneHotEncoder` instead of treating them as continuous numbers, so the model does not assume code `4` is twice code `2`.

7. **Where do the prediction probabilities come from?**
   They come directly from the fitted scikit-learn pipeline's `predict_proba()` method, not from any hardcoded formula.

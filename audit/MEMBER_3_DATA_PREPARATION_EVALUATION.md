# EduGuard – Complete Data Preparation Evaluation
## Member 3 Technical Audit: Data Cleaning, Preprocessing & Feature Engineering

**Project:** EduGuard – Student Dropout Early Warning System<br>
**Auditor:** Senior Machine Learning Engineer, Data Scientist & Code Auditor<br>
**Assigned Sub-System:** Member 3 (Logistic Regression & K-Nearest Neighbours)<br>
**Audit Scope:** Independent, evidence-based verification of raw data, cleaning, schema mapping, preprocessing, and feature engineering<br>
**Date of Audit:** November 15, 2026<br>
**Audit Mode:** Read-Only Technical Audit (No existing project files or datasets modified)

---

## 1. Executive Summary

This independent technical audit evaluates the data preparation, cleaning, preprocessing, and feature engineering foundation developed by the team before **Member 3** initiates model training for **Logistic Regression** and **K-Nearest Neighbours (KNN)**.

### Key Audit Findings
1. **Raw Datasets Verified:** Both raw data sources exist, are intact, and have been empirically validated:
   - **UCI Dataset 697:** $4,424$ rows, $37$ columns, zero missing values, zero duplicates, real-world Portuguese university admissions.
   - **Kaggle Synthetic Dataset:** $10,000$ rows, $19$ columns, $2,011$ missing values across 4 features, zero duplicates, synthetic data. The source Excel file (`student_dropout_dataset_v3 (2).csv.xlsx`) has been preserved, and a verified CSV export (`kaggle_synthetic.csv`) is now available in `data/raw/`.
2. **Data Cleaning & Target Harmonization:**
   - In `pipeline.py` and `config/feature_mapping.json`, target harmonization properly distinguishes `target_mode="preserve"` (UCI 3-class preserved: Graduate $2,209$, Dropout $1,421$, Enrolled $794$; Kaggle binary: $0$: $7,646$, $1$: $2,354$) from `target_mode="binary_dropout"`.
   - In binary dropout mode, active students (`Enrolled`) are mapped to `null` (`<NA>`) and excluded from binary training, resolving the severe risk of incorrectly treating enrolled students as graduates.
3. **Preprocessing Pipeline & Leakage Elimination:**
   - Pre-split global percentile ranking (`raw[c].rank(pct=True)`) has been eliminated in favor of row-level arithmetic (`mean`, `difference`).
   - Train/test splitting ($80/20$ stratified, seed=42) occurs strictly before fitting imputers and scalers.
   - `preprocessing.py` persists the fitted `ColumnTransformer` to disk (`preprocessor.joblib`), ensuring transformation reuse for inference.
4. **Critical Unresolved Architectural Risk – Operational Prediction Horizon:**
   - While cross-row and imputation leakages are resolved, **temporal / prediction-time leakage remains an unresolved design decision**: UCI features include 2nd-semester outcomes (`Curricular units 2nd sem approved`, `grade`, `score_trend`). If the early warning system is intended to intervene at enrollment or during Semester 1, including Semester 2 metrics constitutes look-ahead leakage.
5. **Readiness Summary:**
   - **Data Cleaning:** **READY**
   - **Data Preprocessing:** **READY**
   - **Feature Engineering:** **READY WITH CONDITIONS** (Operational prediction horizon must be documented and scoped).
   - **Overall Member 3 ML Readiness:** **READY WITH CONDITIONS**. Member 3 can immediately proceed with source-specific baseline model training on UCI and Kaggle.

---

## 2. Project Files Inspected

The audit conducted physical code inspections and programmatic checks across the following repository files:

| File Path | Component | Purpose & Audit Scope |
|---|---|---|
| [data/raw/student_dropout_dataset_cleaned.csv](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/data/raw/student_dropout_dataset_cleaned.csv) | Raw Data | Primary empirical dataset (UCI Dataset 697). |
| [data/raw/kaggle_synthetic.csv](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/data/raw/kaggle_synthetic.csv) | Raw Data | Clean CSV export of Kaggle synthetic dataset. |
| [data/raw/student_dropout_dataset_v3 (2).csv.xlsx](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/data/raw/student_dropout_dataset_v3%20(2).csv.xlsx) | Raw Data | Original Excel workbook for Kaggle dataset. |
| [config/feature_mapping.json](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/config/feature_mapping.json) | Configuration | Schema harmonization register and target policy definitions. |
| [pipeline.py](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py) | Ingestion / ETL | CSV validation, feature derivation, and integration engine. |
| [preprocessing.py](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py) | Preprocessing | Train/test splitting, ColumnTransformer, and preprocessor persistence. |
| [docs/feature_mapping.md](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/docs/feature_mapping.md) | Documentation | Specification of common feature concepts and target policies. |
| [docs/integration_methodology.md](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/docs/integration_methodology.md) | Documentation | Protocol for source-specific integrity vs. integrated transfer. |
| [tests/test_pipeline.py](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/tests/test_pipeline.py) | Unit Tests | Verification test suite for upload, validation, mapping, and splitting. |
| [requirements.txt](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/requirements.txt) | Environment | Dependency declarations. |

---

## 3. Actual Dataset Statistics

The physical datasets were loaded and evaluated using Python 3.14.4 and pandas 3.1.1.

```mermaid
flowchart TD
    subgraph UCI["UCI Portuguese Higher Education (Empirical)"]
        U_Rows["4,424 Records"]
        U_Cols["37 Columns"]
        U_Null["0 Missing Values"]
        U_Target["Target: Graduate (2,209) | Dropout (1,421) | Enrolled (794)"]
        U_Scale["Grades: 0 - 20 Scale"]
    end

    subgraph Kaggle["Kaggle Synthetic Dataset (Generated)"]
        K_Rows["10,000 Records"]
        K_Cols["19 Columns"]
        K_Null["2,011 Missing Values across 4 Columns"]
        K_Target["Dropout: 0 (7,646) | 1 (2,354)"]
        K_Scale["GPA: 0.0 - 4.0 Scale"]
    end
```

### Empirical Statistical Profile

| Metric | UCI Portuguese Higher Education | Kaggle Synthetic Dropout |
|---|---|---|
| **Storage Location** | `data/raw/student_dropout_dataset_cleaned.csv` | `data/raw/kaggle_synthetic.csv` |
| **Physical File Size** | $528,802\text{ bytes}$ ($\sim 516.4\text{ KB}$) | $1,507,764\text{ bytes}$ ($\sim 1.44\text{ MB}$) |
| **Row Count** | $4,424\text{ students}$ | $10,000\text{ students}$ |
| **Column Count** | $37\text{ features}$ | $19\text{ features}$ |
| **Target Column** | `Target` | `Dropout` |
| **Target Distribution** | `Graduate`: $2,209$ ($49.93\%$)<br>`Dropout`: $1,421$ ($32.12\%$)<br>`Enrolled`: $794$ ($17.95\%$) | `0` (Retained): $7,646$ ($76.46\%$)<br>`1` (Dropout): $2,354$ ($23.54\%$) |
| **Missing Cells** | **$0$** ($0.00\%$) | **$2,011$** ($1.06\%$ of all matrix cells) |
| **Columns with Missing Data** | None | • `Family_Income`: $500$ ($5.0\%$)<br>• `Study_Hours_per_Day`: $500$ ($5.0\%$)<br>• `Stress_Index`: $500$ ($5.0\%$)<br>• `Parental_Education`: $511$ ($5.11\%$) |
| **Exact Duplicate Rows** | $0$ | $0$ |
| **Duplicates (excluding ID)**| N/A | $0$ (Verified with `Student_ID` dropped) |
| **Student Identifier** | None (Fully anonymized) | `Student_ID` ($1\text{ to }10,000$, sequential integer) |
| **Academic Scale** | Portuguese higher-education ($0\text{ to }20$) | US Grade Point Average ($0.0\text{ to }4.0$) |

---

## 4. Part 1 – Data Cleaning Evaluation

### 4.1 Missing Values Analysis
* **UCI Dataset:** Exactly zero missing values across all 37 columns. No imputation is required for UCI.
* **Kaggle Dataset:** Missingness is restricted to 4 specific attributes ($5.0\%\text{--}5.11\%$ per column). The pattern indicates Missing Completely at Random (MCAR) or Missing at Random (MAR) as part of synthetic data generation.
* **Imputation Timing & Protocol:**
  - Imputation is **not performed globally on raw data**.
  - In [preprocessing.py: lines 45–48](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L45-L48), missing values are addressed post-split inside a `ColumnTransformer`:
    - Numeric features: `SimpleImputer(strategy='median', add_indicator=True)`. Median is robust to positive skewness in `Family_Income`. The indicator preserves missingness signal.
    - Categorical features: `SimpleImputer(strategy='most_frequent')` for `Parental_Education`.
  - Imputers fit strictly on $X_{\text{train}}$ and only transform $X_{\text{test}}$.

### 4.2 Duplicate Records Audit
* **Observed Duplicates:** Both `student_dropout_dataset_cleaned.csv` and `kaggle_synthetic.csv` have **0 exact duplicate rows**.
* **ID Redundancy Check:** In Kaggle, dropping `Student_ID` and testing `df.drop(columns=['Student_ID']).duplicated().sum()` confirms **0 duplicates**. Every record represents a distinct profile.
* **Pipeline Behavior:** [pipeline.py: line 61](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L61) tracks and records duplicates in metadata logs rather than silently dropping rows, which is correct auditing practice.

### 4.3 Invalid and Inconsistent Values
* **Age Ranges:**
  - UCI: Minimum $17$, Maximum $70$, Mean $23.27$. The maximum of 70 represents adult learners (non-traditional students), documented as valid in Portuguese higher education.
  - Kaggle: Minimum $17.0$, Maximum $29.6$, Mean $21.03$. Plausible for undergraduate populations.
* **Academic Ranges:**
  - UCI: 1st semester grade ($0.0\text{ to }18.88$); 2nd semester grade ($0.0\text{ to }18.57$). Zeroes represent students who did not attend evaluations or withdrew early.
  - Kaggle: `GPA`, `Semester_GPA`, `CGPA` all bounded strictly in $[0.0, 4.0]$.
* **Attendance & Lifestyle:**
  - Kaggle: `Attendance_Rate` ranges from $38.2\%\text{ to }100.0\%$. `Stress_Index` is bounded strictly in $[1.0, 10.0]$. `Assignment_Delay_Days` is $0\text{ to }8\text{ days}$.
* **Data Types:** All columns conform to expected types (`float64`, `int64`, or `str`).

### 4.4 Target Variable Validation
* **UCI Target:**
  - Multiclass strings: `Graduate` ($2,209$), `Dropout` ($1,421$), `Enrolled` ($794$).
  - In `target_mode="preserve"`, all three categories are preserved without distortion.
  - In `target_mode="binary_dropout"`, [pipeline.py: lines 125–130](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L125-L130) maps:
    $$\text{Dropout} \rightarrow 1, \quad \text{Graduate} \rightarrow 0, \quad \text{Enrolled} \rightarrow \text{null } (\texttt{<NA>})$$
  - Active students (`Enrolled`) are **excluded from binary classification** rather than falsely labeled as non-dropouts. In `preprocessing.py: line 26`, rows with `target.isna()` are dropped prior to splitting, ensuring binary models train strictly on completed outcomes.
* **Kaggle Target:**
  - Integer labels: $0$ (Retained; $7,646$) and $1$ (Dropout; $2,354$).
  - Mapped directly via `{"0": 0, "1": 1}`. Zero unmapped labels.

### 4.5 Data Cleaning Classification Matrix

| Check | UCI Dataset | Kaggle Dataset | Evaluation | Notes / Code Reference |
|---|:---:|:---:|:---:|---|
| Missing Value Detection | PASS | PASS | **PASS** | Detected & logged in [pipeline.py: line 60](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L60). |
| Missing Imputation Timing | PASS | PASS | **PASS** | Imputation strictly inside `ColumnTransformer` post-split. |
| Duplicate Row Handling | PASS | PASS | **PASS** | Verified 0 duplicates in both datasets. |
| Numerical Boundary Check | PASS | PASS | **PASS** | All values within physical domain boundaries. |
| Categorical Schema Validity | PASS | PASS | **PASS** | Discrete categories verified. |
| Multiclass Target Preservation | PASS | NOT APPLICABLE | **PASS** | Preserved via `target_mode="preserve"`. |
| Binary Target Harmonization | PASS | PASS | **PASS** | `Enrolled` mapped to null; Kaggle integer target verified. |
| Student ID Exclusion | NOT APPLICABLE | PASS | **PASS** | Omitted from mapping allowlist; zero ID leakage. |

---

## 5. Part 2 – Data Preprocessing Evaluation

### 2.1 Train/Test Splitting
* **Implementation:** [preprocessing.py: lines 33–36](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L33-L36).
* **Ratio & Seed:** 80% train / 20% test partition, `random_state=42`.
* **Stratification:** Configured via `stratify=stratify` where `stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None`. Preserves exact target proportions across splits.
* **Splitting Sequence:** Splitting is performed on line 34, **prior** to any call to `prep.fit_transform()` on line 50.

### 2.2 Imputation & Categorical Encoding
* **Numeric Imputation:** `SimpleImputer(strategy='median', add_indicator=True)` fits on $X_{\text{train}}$ only.
* **Categorical Imputation:** `SimpleImputer(strategy='most_frequent')` fits on $X_{\text{train}}$ only.
* **One-Hot Encoding:** `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` handles unseen categorical levels during testing without throwing runtime exceptions.
* **Target Segregation:** Target columns (`target_original`, `target_binary_dropout`) and provenance (`source`) are popped from feature sets before transformation.

### 2.3 Numerical Scaling
* **Implementation:** `StandardScaler()` inside the numeric pipeline.
* **Fitting Verification:** Fits strictly on training split ($X_{\text{train}}$); applies `transform()` to $X_{\text{test}}$.
* **Readiness for Models:**
  - **KNN:** Satisfies distance-scale requirements. Without this, features with large numeric ranges (e.g., `Attendance_Rate` $\sim 100$) would dominate distance calculations over smaller ranges (e.g., `score_trend` $\sim 1.0$).
  - **Logistic Regression:** Guarantees stable gradient descent convergence and comparable $L_1/L_2$ regularization penalties across features.

### 2.4 Preprocessing Persistence
* **Artifact Output:** [preprocessing.py: line 61](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L61) persists the fitted `ColumnTransformer` using:
  ```python
  joblib.dump(prep, output_dir / "preprocessor.joblib")
  ```
* **Verification:** Loaded back and verified in `tests/test_pipeline.py: lines 122–126`. Successfully transforms unseen 5-row inference test payloads.
* **Deployment Recommendation:** For production serving in `main.py`, Member 3 should save the complete end-to-end `sklearn.pipeline.Pipeline([('preprocessor', prep), ('model', clf)])` rather than managing separate preprocessing and model files.

---

## 6. Part 3 – Feature Engineering & Data Leakage Assessment

### 6.1 Feature Mapping Audit

All mapped features from [config/feature_mapping.json](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/config/feature_mapping.json) were audited against the physical raw columns:

| Harmonised Concept | UCI Source Column(s) & Derivation | Kaggle Source Column(s) & Derivation | Semantic Equivalency Assessment |
|---|---|---|---|
| `age` | `Age at enrollment` (direct) | `Age` (direct) | **Valid:** Identical concept in years. |
| `gender` | `Gender` (0: female, 1: male) | `Gender` ('Female', 'Male') | **Valid:** Harmonized via downstream one-hot encoder. |
| `scholarship` | `Scholarship holder` (0, 1) | `Scholarship` ('No', 'Yes') | **Valid:** Binary indicator of financial scholarship. |
| `parental_education` | Max of Mother's and Father's qualifications | `Parental_Education` (ordinal string) | **Caution:** UCI uses integer codes ($1\text{--}44$); Kaggle uses education levels ('High School', 'Bachelor'). Should be treated as distinct categoricals. |
| `overall_academic_score` | Mean of Sem 1 & Sem 2 grade | `CGPA` | **Caution:** Scale discrepancy (0–20 vs 0.0–4.0). Requires within-source scaling. |
| `latest_semester_score` | `Curricular units 2nd sem (grade)` | `Semester_GPA` | **Caution:** Scale discrepancy. |
| `score_trend` | Difference: `2nd sem grade - 1st sem grade` | Difference: `Semester_GPA - CGPA` | **Valid:** Row-wise delta. Positive = trajectory improvement. |
| `engagement_rate` | $1 - (\text{2nd sem without eval} / \text{enrolled})$ | `Attendance_Rate` | **Caution:** UCI is a participation proxy; Kaggle is literal class attendance percentage. |
| `financial_stress_flag` | Debtor OR tuition fees late | `null` (unmapped) | **Valid:** Explicitly unmapped in Kaggle to preserve data truth. |
| `source` | `uci_portuguese` | `kaggle_synthetic` | **Valid:** Provenance tracking. Excluded from predictors. |

### 6.2 Data Leakage Classification

```mermaid
flowchart LR
    subgraph LeakageAudit["Data Leakage Risk Assessment"]
        L1["Cross-Row Leakage\n(Global Percentile Ranking)"] -->|RESOLVED| S1["Row-level arithmetic (mean, diff)"]
        L2["Split Leakage\n(Imputers & Scalers)"] -->|RESOLVED| S2["Fitted strictly on X_train"]
        L3["Target Leakage\n(ID & Label Overwrite)"] -->|RESOLVED| S3["Student_ID dropped, labels isolated"]
        L4["Temporal / Look-Ahead Leakage\n(2nd Semester Grades)"] -->|UNRESOLVED RISK| S4["Operational Prediction Horizon Undefined"]
    end
```

#### 1. Cross-Row Leakage: **RESOLVED**
* In earlier iterations, `raw[c].rank(pct=True)` ranked all rows globally before train/test splitting.
* In [pipeline.py: lines 173–178](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L173-L178), feature derivations now execute purely within each student's record (`operation="mean"`, `operation="difference"`). No record depends on any other record.

#### 2. Preprocessing / Split Leakage: **RESOLVED**
* Imputation medians and scaling parameters ($\mu, \sigma$) are computed exclusively on $X_{\text{train}}$. $X_{\text{test}}$ is strictly transformed using the frozen parameters.

#### 3. Temporal / Prediction-Time Leakage: **UNRESOLVED DESIGN RISK**
* **The Problem:** In an academic early warning system, **when** is the prediction made?
  - **Scenario 1 (Admission Stage):** The goal is to detect at-risk students upon matriculation. Features like `Curricular units 1st sem (grade)` and `Curricular units 2nd sem (grade)` do not exist yet. Including them is look-ahead leakage.
  - **Scenario 2 (End of Semester 1):** Interventions occur midway through the first year. In this scenario, 1st semester units are available, but 2nd semester units (`latest_semester_score`, `score_trend`) represent future information.
  - **Scenario 3 (End of Year 1):** Predicts dropout prior to Year 2. All 1st and 2nd semester metrics are legitimate.
* **Audit Verdict:** The codebase currently derives features assuming **Scenario 3** without formal documentation. Member 3 must document that baseline models represent an **End-of-Year-1 early warning model**, or configure feature ablation subsets for Admission-stage vs. Year-1-stage predictions.

---

## 7. Part 4 – Dataset-Specific Evaluation

### 7.1 UCI Higher Education Dataset
* **Strengths:** High data quality, zero missing values, real-world university records from Portugal, fine-grained semester progress indicators.
* **Challenges:** Moderate class imbalance (Graduate $50\%$, Dropout $32\%$, Enrolled $18\%$).
* **Readiness:** **FULLY READY** for:
  - 3-class classification (`target_original`).
  - Binary dropout classification (`target_binary_dropout`, with `Enrolled` excluded).

### 7.2 Kaggle Synthetic Dataset
* **Strengths:** Large sample size ($10,000$ instances), intuitive behavioral features (`Attendance_Rate`, `Study_Hours_per_Day`, `Stress_Index`).
* **Challenges:** Synthetic distribution artifacts; significant class imbalance ($76.5\%$ retained vs $23.5\%$ dropout; $\sim 3.25:1$ ratio).
* **Readiness:** **FULLY READY** for binary dropout modeling.

### 7.3 Integration & Transfer Recommendations
1. **Source-Specific Modeling (Primary):** Member 3 must benchmark Logistic Regression and KNN on **UCI-alone** and **Kaggle-alone** first. This establishes clean, scientifically defensible baselines without cross-domain confounding.
2. **Integrated / Pooled Experiments (Secondary / Exploratory):** Combining UCI and Kaggle ($14,424$ rows) should be treated as an exploratory harmonization experiment. Because lifestyle metrics in Kaggle have no UCI counterpart, and curricular unit metrics in UCI have no Kaggle counterpart, pooling creates substantial structural missingness.
3. **Cross-Source Transfer:** Training strictly on Kaggle and testing on UCI (or vice-versa) is scientifically invalid because the underlying features do not share common measurement units or definitions.

---

## 8. Part 5 – Testing & Verification Execution

The complete unit test suite was executed in the virtual environment:

```powershell
Set-Location "Student-Dropout-Early-Warning-System"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Actual Test Run Output
```text
test_actual_feature_mapping_has_no_placeholders (test_pipeline.PipelineTests.test_actual_feature_mapping_has_no_placeholders) ... ok
test_actual_kaggle_synthetic_csv_and_mapping (test_pipeline.PipelineTests.test_actual_kaggle_synthetic_csv_and_mapping) ... ok
test_actual_uci_target_harmonization_preserves_three_classes_and_binary (test_pipeline.PipelineTests.test_actual_uci_target_harmonization_preserves_three_classes_and_binary) ... ok
test_duplicate_headers_rejected (test_pipeline.PipelineTests.test_duplicate_headers_rejected) ... ok
test_integration_concatenates_and_preserves_labels (test_pipeline.PipelineTests.test_integration_concatenates_and_preserves_labels) ... ok
test_integration_rejects_unmapped_binary_label (test_pipeline.PipelineTests.test_integration_rejects_unmapped_binary_label) ... ok
test_preprocessing_saves_reusable_preprocessor_without_leakage (test_pipeline.PipelineTests.test_preprocessing_saves_reusable_preprocessor_without_leakage) ... ok
test_upload_file_type_contract (test_pipeline.PipelineTests.test_upload_file_type_contract) ... ok
test_validation_reports_missing_values (test_pipeline.PipelineTests.test_validation_reports_missing_values) ... ok

----------------------------------------------------------------------
Ran 9 tests in 3.632s

OK
```

* **Tests Passed:** $9/9$ ($100\%$).
* **Tests Failed:** $0$.
* **Tests Skipped:** $0$.
* **Verification Scope:** The test suite verifies file type rejection, missing value reporting, real dataset loading ($10,000$ Kaggle rows, $4,424$ UCI rows), zero mapping placeholders, binary target null mapping, and `preprocessor.joblib` persistence.

---

## 9. Part 6 – Model-Specific Readiness for Member 3

```mermaid
flowchart TD
    subgraph PrepOutput["Fitted Preprocessor (ColumnTransformer)"]
        Num["Numeric: Median Impute + StandardScaler"]
        Cat["Categorical: Mode Impute + OneHotEncoder"]
    end

    PrepOutput --> LR["Logistic Regression Ready"]
    PrepOutput --> KNN["KNN Ready"]

    LR -.-> LR_Check["Scaled features ensure stable convergence\nSupports balanced class weights\nOutputs calibrated predict_proba"]
    KNN -.-> KNN_Check["Standardized Euclidean distances\nRequires checking one-hot dimensionality\nOutputs predict_proba via neighbor voting"]
```

### 9.1 Logistic Regression Readiness
* **Input Compatibility:** **EXCELLENT**. `StandardScaler` ensures all numeric features have zero mean and unit variance, enabling standard $L_2$ (`Ridge`) regularization and fast optimizer convergence.
* **Target Compatibility:** Supports both binary dropout ($0, 1$) and multiclass (`multinomial` for UCI's 3 classes).
* **Imbalance Handling:** Member 3 can directly configure `class_weight='balanced'` in `scikit-learn` to address the $76.5:23.5$ Kaggle imbalance.
* **Probability Output:** Logistic regression natively outputs calibrated prediction probabilities via `predict_proba()`, which is directly applicable to EduGuard's risk tiers (Low / Medium / High Risk).

### 9.2 K-Nearest Neighbours (KNN) Readiness
* **Input Compatibility:** **GOOD**. Feature scaling is strictly required for KNN because distance metrics (Euclidean / Manhattan) are scale-dependent. `StandardScaler` guarantees that attendance or income does not overwhelm grade features.
* **Dimensionality Consideration:** In the harmonized dataset, one-hot encoding produces a compact feature space ($\sim 11\text{ to }14$ features), which is ideal for KNN. However, if raw UCI categorical columns (such as `Course` with 17 levels or `Mother's qualification` with 44 levels) are one-hot encoded, the curse of dimensionality will degrade distance metric accuracy.
* **Probability Output:** KNN supports `predict_proba()` based on the fraction of local neighbors belonging to the positive class.

---

## 10. Comprehensive Verification Matrix

| Area | Component | Target Standard | Status | Evidence Reference |
|---|---|---|:---:|---|
| **Cleaning** | UCI Dataset Integrity | Zero missing, zero duplicates | **PASS** | `student_dropout_dataset_cleaned.csv`: verified ($4,424 \times 37$). |
| **Cleaning** | Kaggle CSV Availability | Valid CSV format, correct headers | **PASS** | `kaggle_synthetic.csv`: verified ($10,000 \times 19$). |
| **Cleaning** | Duplicate Management | Documented, no silent row deletion | **PASS** | [pipeline.py: line 61](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L61); unit tests pass. |
| **Cleaning** | Target Integrity | `Enrolled` excluded from binary | **PASS** | [pipeline.py: line 128](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L128); `Enrolled` maps to null. |
| **Preprocessing** | Splitting Protocol | Stratified $80/20$, fixed seed | **PASS** | [preprocessing.py: line 34](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L34) (`seed=42`). |
| **Preprocessing** | Imputation Timing | Fitted strictly on $X_{\text{train}}$ | **PASS** | [preprocessing.py: line 45](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L45). |
| **Preprocessing** | Scaling Timing | Fitted strictly on $X_{\text{train}}$ | **PASS** | [preprocessing.py: line 45](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L45). |
| **Preprocessing** | Preprocessor Persistence| Saved and loadable for inference | **PASS** | [preprocessing.py: line 61](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/preprocessing.py#L61) (`preprocessor.joblib`). |
| **Engineering** | Cross-Row Leakage | Zero cross-row dependencies | **PASS** | [pipeline.py: lines 173–178](file:///c:/Users/DELL/Documents/Quick%20Share/Sem%205/ML/Project/Student-Dropout-Early-Warning-System/pipeline.py#L173-L178); row-level arithmetic. |
| **Engineering** | Temporal Leakage | Operational horizon scoped | **WARNING** | 2nd-semester features assume an End-of-Year-1 prediction window. |
| **Engineering** | Identifier Leakage | `Student_ID` excluded from inputs | **PASS** | Omitted from mapping allowlist. |
| **Testing** | Automated Suite | Discoverable and passing | **PASS** | `unittest discover -s tests -v`: 9/9 tests pass. |

---

## 11. Required Adjustments & Guidance for Member 3

Before writing the first lines of model training code, Member 3 should observe these guidelines:

1. **Document Prediction Timeframe:** Formally state in the ML methodology that the current models evaluate **End-of-First-Year** risk (where 1st and 2nd semester metrics are known).
2. **Implement Reusable Evaluation Utility (`ml/evaluate.py`):** Author a scoring function calculating:
   - Confusion Matrix ($\text{TN}, \text{FP}, \text{FN}, \text{TP}$).
   - Recall on Dropouts (critical metric to minimize false negatives).
   - Precision, F1-Score, and ROC-AUC.
3. **Encapsulate Composite Pipelines:** When saving final models, wrap the `preprocessor` and estimator into a unified pipeline:
   ```python
   full_pipeline = Pipeline([
       ('preprocessor', preprocessor),
       ('classifier', LogisticRegression(class_weight='balanced'))
   ])
   joblib.dump(full_pipeline, 'ml/saved_models/logistic_regression.joblib')
   ```

---

## 12. Final Readiness Decision

### Component Readiness Decisions:

$$\begin{aligned}
\textbf{A. Data Cleaning:} &\quad \mathbf{\text{READY}} \\
\textbf{B. Data Preprocessing:} &\quad \mathbf{\text{READY}} \\
\textbf{C. Feature Engineering:} &\quad \mathbf{\text{READY WITH CONDITIONS}} \quad (\text{Scope prediction horizon to Year-1})
\end{aligned}$$

---

### OVERALL MEMBER 3 ML DEVELOPMENT READINESS:

# **READY WITH CONDITIONS**

### Conditions for Model Development:
1. **Primary Focus on Source-Specific Modeling:** Begin by training Logistic Regression and KNN on **UCI-alone** (3-class and binary) and **Kaggle-alone** (binary).
2. **Explicit Timeframe Context:** State in all academic reports that 2nd-semester performance metrics represent an end-of-year retention warning.
3. **Pipeline Persistence:** Persist unified `Pipeline` objects for deployment in the FastAPI backend.

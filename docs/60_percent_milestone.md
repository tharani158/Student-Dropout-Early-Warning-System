# EduGuard: 60% ML milestone

This milestone follows the lecturer's four required areas: problem analysis;
completed preprocessing and feature engineering; implementation of up to three
models; and model evaluation. The proposal describes a larger final system.
Clustering, PCA, SHAP, SMOTE, fairness analysis, and the remaining classifiers
are outside this milestone and should be added only in the later project phase.

## 1. Problem analysis

Student attrition can interrupt a student's education and waste university
resources. The project studies whether information available in student records
can identify outcomes associated with dropout early enough to support voluntary
human intervention. This is a supervised classification problem: historical
records have known outcomes, and a model estimates an outcome for an unseen
record. It is a decision-support experiment, not an automated decision about a
student.

The project has two distinct sources. The Kaggle source is a synthetic 10,000-row
dataset with a binary `Dropout` label and approximately 23.5% positive cases.
The UCI Portuguese source has 4,424 rows and three outcomes: Dropout, Graduate,
and Enrolled. Its Enrolled cases are unresolved at the observation point, so this
milestone retains all three classes for UCI rather than silently treating
Enrolled as a graduate. Results from the two sources are reported separately:
their schemas, outcome meanings, grading scales, and populations are not
interchangeable. A pooled experiment is not used to claim generalisation.

The evaluation must consider missed dropout cases and false alarms as well as
overall correctness. The main interpretation uses dropout recall, dropout F1,
precision-recall AUC, macro F1, Matthews correlation, and confusion matrices.
The UCI stage comparison also makes the timing-versus-information trade-off
visible: later semesters may improve prediction but provide less advance notice.
The Kaggle data is synthetic, and the UCI data represents a single country;
neither establishes performance at a Sri Lankan university.

## 2. Preprocessing and feature engineering

`pipeline.py` checks uploaded CSV structure and reports missing values and
duplicates. `preprocessing.py` demonstrates stratified splitting and training-
only fitting of imputers, encoders, and scalers. The model trainer applies the
same leakage rule inside each cross-validation fold and again to the final
training split. Test rows are not used for fitting, imputation, encoding,
scaling, or hyperparameter selection.

The UCI experiment has three prediction times:

| Stage | Available inputs |
|---|---|
| Enrolment | Admission, demographic, application, and economic indicators |
| After semester 1 | Enrolment inputs plus first-semester records and approval/evaluation rates |
| After semester 2 | Earlier inputs plus second-semester records, rates, and grade trend |

UCI code-valued fields are treated as categories, avoiding the false assumption
that a larger code is always a larger quantity. Derived approval and evaluation
rates use only information available after their respective semester. The
second-semester grade trend is absent from earlier stages.

For Kaggle, `Student_ID` and the target are removed from predictors. Missing
numeric values are median-imputed with missingness indicators; categorical
values are most-frequent-imputed and one-hot encoded. Row-local engineered
features include the semester-to-cumulative GPA gap, travel time relative to
study time, and assignment-delay bands. Background, behavioural, academic, and
all-feature experiments are reported separately. Income quartile thresholds
are not computed across the full dataset before splitting, which would leak
information from test records. The collection time of its GPA fields is not
documented in this checkout, so academic-feature results are exploratory and
must not be described as enrollment-time predictions without verifying when
those grades were recorded.

The existing configuration in `config/feature_mapping.json` remains a
conservative exploratory mapping. The sources have different feature
definitions, so standalone source-specific experiments are the primary results.

## 3. Models

The milestone implements three classifiers, within the lecturer's limit:

1. **Logistic Regression**: an interpretable linear baseline with balanced class
   weights.
2. **K-Nearest Neighbours**: a distance-based comparison with standardized
   numerical features.
3. **Decision Tree**: a non-linear model with a directly inspectable tree
   structure and class weights.

Small, documented parameter grids are selected by stratified cross-validation
on training data. The selection score is F1 for the binary Kaggle target and
macro F1 for the three-class UCI target. The held-out test set is evaluated only
after selection. All preprocessing and the fitted estimator are persisted as
one joblib pipeline per model and experiment.

## 4. Evaluation and reproducibility

The split is stratified 80/20 with random seed 42. The default is five-fold
stratified cross-validation. Each experiment saves metrics, classification
report, confusion matrix, test predictions with class probabilities, and the
fitted pipeline. `model_comparison.csv` summarizes the experiments. Metrics
include accuracy, macro precision/recall/F1, weighted F1, Matthews correlation,
class-specific precision/recall/F1, and dropout PR-AUC. Binary runs also include
ROC-AUC. `precision_at_top_20_percent` measures the share of dropout cases among
the highest-risk fifth of test predictions; it is a ranking summary, not a
validated intervention threshold.

Run from the repository root after installing `requirements.txt` and obtaining
the two source files:

```powershell
python download_datasets.py
python -m ml.train_models
```

To pass explicit paths or change output location:

```powershell
python -m ml.train_models --uci data/raw/uci_portuguese.csv `
  --kaggle data/raw/kaggle_synthetic.csv --output data/experiments
```

Generated data and experiment artifacts are ignored by Git. The datasets are
not included in this repository, so model metrics and trained checkpoints are
created locally when the data has been downloaded. Do not present an unrun
experiment as a measured result.

## Remaining work after the 60% checkpoint

The proposal's later objectives include broader model comparisons, resampling,
clustering, PCA, explanation, subgroup checks, risk-band threshold selection,
and deployment integration. They are intentionally not represented as
completed in this milestone. The next report should discuss actual saved
metrics, limitations, and whether performance changes across UCI stages and
Kaggle feature groups.

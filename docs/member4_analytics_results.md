# Member 4 analytics results

This run used the team's `combined_feature_engineered.csv` from `origin/main` at `f10ce38`. The pooled dataset contained 14,424 records, of which 26.17% were labeled dropout. It combined Kaggle synthetic data and UCI records. The 562 exact duplicate canonical rows remain in the descriptive analytics. The training split keeps identical normalized feature vectors together to prevent them from crossing between the 8,655 training, 2,885 validation, and 2,884 holdout records.

## Supervised models

| Model | Holdout ROC AUC | Average precision | Accuracy | F1 | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 0.803 | 0.651 | 79.9% | 0.529 | 43.2% |
| LightGBM | 0.811 | 0.668 | 80.5% | 0.532 | 42.4% |

LightGBM ranked first by training cross-validation ROC AUC and was used for the dashboard's risk distribution. Its validation-derived lower and upper cutoffs were 0.125 and 0.571, displayed here rounded. On the holdout set it assigned 1,197 records to Low Risk, 1,339 to Medium Risk, and 348 to High Risk. At the upper cutoff, validation precision was 75.1% and recall was 36.4%. The high-band precision therefore comes with limited coverage of recorded dropout cases. The exact cutoffs and corresponding validation metrics for both models are in `training_summary.json`.

## Clustering and PCA

The maximum tested K-Means silhouette selected six clusters on a reproducible sample of 3,000 records. All three methods used this count.

| Method | Silhouette | Davies–Bouldin | Adjusted Rand vs. recorded outcome |
| --- | ---: | ---: | ---: |
| K-Means | 0.367 | 1.051 | 0.050 |
| Ward hierarchical | 0.376 | 1.031 | 0.005 |
| Gaussian mixture | 0.296 | 2.046 | 0.001 |

Ward gave the strongest separation by these internal metrics. K-Means had the strongest agreement with the binary outcome, though agreement remained low. One K-Means group had 419 sampled records and a 64.9% observed dropout rate. K-Means and Ward each produced a group of 31 UCI records with a 100% recorded dropout rate. Its size and single-source composition limit generalization. Cluster membership describes patterns in the combined features.

PC1 explained 25.16% of variance and PC2 explained 21.99%, totaling 47.15%. The scatterplot displays 650 points from the analysis sample, so it provides a partial view of the analyzed feature space.

## Explainability

On a reproducible sample of 100 holdout records per model, the three largest mean absolute SHAP contributions were:

| XGBoost feature | Mean absolute SHAP | LightGBM feature | Mean absolute SHAP |
| --- | ---: | --- | ---: |
| Recent academic score | 0.710 | Overall academic score | 0.695 |
| Overall academic score | 0.617 | Recent academic score | 0.503 |
| Engagement proxy | 0.267 | Engagement proxy | 0.201 |

The values are measured in each model's raw margin. They show that both fitted models relied strongly on academic scores and give a starting point for interpreting individual predictions. Feature measurement timing, the mixed real and synthetic sources, and the pooled holdout limit conclusions about deploying the models in a particular institution. The underlying JSON report contains the full per-model importance lists and cluster profiles, and the SVG provides exportable aggregate charts.

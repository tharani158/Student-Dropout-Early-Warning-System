"""Phase 8: Unit and Integration Tests for Logistic Regression, KNN, Evaluation, and Prediction."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from ml.data_prep import (
    CATEGORICAL_FEATURES,
    DEFAULT_UCI_EXP_DIR,
    EXCLUDED_COLUMNS,
    NUMERIC_FEATURES,
    prepare_uci_binary_experiment,
)
from ml.evaluate import DEFAULT_RESULTS_DIR, evaluate_models, load_test_data
from ml.predict import predict_student_dropout
from ml.train_models import DEFAULT_MODELS_DIR, train_knn, train_logistic_regression


class MLModelsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_record = {
            "age": 20.0,
            "gender": "1",
            "scholarship": "0",
            "parental_education": "1",
            "overall_academic_score": 12.5,
            "latest_semester_score": 13.0,
            "score_trend": 1.0,
            "engagement_rate": 0.9,
            "financial_stress_flag": "0",
        }

    def test_uci_binary_experiment_excludes_enrolled_and_leakage(self):
        summary_path = DEFAULT_UCI_EXP_DIR / "dataset_summary.json"
        self.assertTrue(summary_path.exists(), "dataset_summary.json missing in data/experiments/uci_binary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        self.assertEqual(summary["excluded_enrolled_rows"], 794)
        self.assertEqual(summary["binary_rows_total"], 3630)
        self.assertEqual(summary["binary_target_counts"], {"0": 2209, "1": 1421})
        self.assertEqual(summary["train_rows"] + summary["test_rows"], 3630)

        X_train = pd.read_csv(DEFAULT_UCI_EXP_DIR / "raw_X_train.csv")
        X_test = pd.read_csv(DEFAULT_UCI_EXP_DIR / "raw_X_test.csv")
        self.assertEqual(list(X_train.columns), list(X_test.columns))
        self.assertFalse(set(X_train.columns) & EXCLUDED_COLUMNS)
        self.assertFalse(any(col.lower().endswith("_id") for col in X_train.columns))

    def test_both_models_train_on_identical_splits_and_predict(self):
        X_train = pd.read_csv(DEFAULT_UCI_EXP_DIR / "raw_X_train.csv").head(120)
        for col in CATEGORICAL_FEATURES:
            X_train[col] = X_train[col].astype(str)
        y_train = pd.read_csv(DEFAULT_UCI_EXP_DIR / "y_train.csv")["target_binary_dropout"].head(120).astype(int)

        lr_pipe, lr_info = train_logistic_regression(X_train, y_train, seed=42, cv_splits=3)
        knn_pipe, knn_info = train_knn(X_train, y_train, seed=42, cv_splits=3)

        self.assertIn("best_params", lr_info)
        self.assertIn("best_params", knn_info)

        X_test, y_test = load_test_data(DEFAULT_UCI_EXP_DIR)
        X_test_sub = X_test.head(20)
        lr_proba = lr_pipe.predict_proba(X_test_sub)[:, 1]
        knn_proba = knn_pipe.predict_proba(X_test_sub)[:, 1]

        self.assertEqual(len(lr_proba), len(knn_proba))
        self.assertTrue(((lr_proba >= 0.0) & (lr_proba <= 1.0)).all())
        self.assertTrue(((knn_proba >= 0.0) & (knn_proba <= 1.0)).all())

    def test_saved_pipelines_load_and_use_identical_test_samples(self):
        lr_path = DEFAULT_MODELS_DIR / "logistic_regression_uci_binary.joblib"
        knn_path = DEFAULT_MODELS_DIR / "knn_uci_binary.joblib"
        self.assertTrue(lr_path.exists(), "Saved Logistic Regression pipeline missing")
        self.assertTrue(knn_path.exists(), "Saved KNN pipeline missing")

        lr_pipe = joblib.load(lr_path)
        knn_pipe = joblib.load(knn_path)

        X_test, y_test = load_test_data(DEFAULT_UCI_EXP_DIR)
        self.assertEqual(len(X_test), 726)
        self.assertEqual(len(y_test), 726)

        lr_probs = lr_pipe.predict_proba(X_test)
        knn_probs = knn_pipe.predict_proba(X_test)

        self.assertEqual(lr_probs.shape, (726, 2))
        self.assertEqual(knn_probs.shape, (726, 2))
        self.assertTrue(((lr_probs >= 0.0) & (lr_probs <= 1.0)).all())
        self.assertTrue(((knn_probs >= 0.0) & (knn_probs <= 1.0)).all())

    def test_evaluation_artifacts_and_metrics_generated(self):
        metrics_path = DEFAULT_RESULTS_DIR / "evaluation_metrics.json"
        comp_path = DEFAULT_RESULTS_DIR / "model_comparison.csv"
        self.assertTrue(metrics_path.exists(), "evaluation_metrics.json missing")
        self.assertTrue(comp_path.exists(), "model_comparison.csv missing")

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        for model_key in ("Logistic Regression", "KNN"):
            self.assertIn(model_key, metrics)
            m = metrics[model_key]
            for metric_name in ("accuracy", "precision_dropout", "recall_dropout", "specificity", "f1_dropout", "roc_auc", "pr_auc"):
                self.assertGreaterEqual(m[metric_name], 0.0)
                self.assertLessEqual(m[metric_name], 1.0)
            cm = m["confusion_matrix"]
            self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], 726)

        for plot_name in ("roc_curves.png", "precision_recall_curves.png", "confusion_matrices.png", "model_comparison.png"):
            self.assertTrue((DEFAULT_RESULTS_DIR / plot_name).exists(), f"Missing plot: {plot_name}")

    def test_prediction_function_and_validation(self):
        for model_name in ("logistic_regression", "knn"):
            res = predict_student_dropout(self.sample_record, model_name=model_name)
            self.assertEqual(res["model_used"], model_name)
            self.assertIn(res["predicted_class"], (0, 1))
            self.assertIn(res["predicted_label"], ("Graduate", "Dropout"))
            self.assertGreaterEqual(res["dropout_probability"], 0.0)
            self.assertLessEqual(res["dropout_probability"], 1.0)
            self.assertAlmostEqual(res["dropout_probability"] + res["graduate_probability"], 1.0, places=5)

        # Missing required field -> ValueError
        bad_missing = dict(self.sample_record)
        bad_missing.pop("age")
        with self.assertRaisesRegex(ValueError, "Missing required"):
            predict_student_dropout(bad_missing, model_name="logistic_regression")

        # Invalid numeric value -> ValueError
        bad_num = dict(self.sample_record, age="not-a-number")
        with self.assertRaisesRegex(ValueError, "valid number"):
            predict_student_dropout(bad_num, model_name="knn")

        # Invalid model name -> ValueError
        with self.assertRaisesRegex(ValueError, "Unsupported model"):
            predict_student_dropout(self.sample_record, model_name="random_forest")

    def test_ml_fastapi_endpoints_and_ui_served(self):
        from fastapi.testclient import TestClient
        from main import app

        client = TestClient(app)

        # Health & UI
        self.assertEqual(client.get("/api/health").status_code, 200)
        html = client.get("/").text
        self.assertIn("page-prediction", html)

        # Model info
        models_resp = client.get("/api/ml/models")
        self.assertEqual(models_resp.status_code, 200)
        models_data = models_resp.json()
        self.assertTrue(models_data["models"]["logistic_regression"]["available"])
        self.assertTrue(models_data["models"]["knn"]["available"])

        # Metrics & Plots
        metrics_resp = client.get("/api/ml/metrics")
        self.assertEqual(metrics_resp.status_code, 200)
        metrics_data = metrics_resp.json()
        self.assertIn("Logistic Regression", metrics_data["metrics"])
        self.assertIn("KNN", metrics_data["metrics"])
        self.assertEqual(client.get("/api/ml/plots/roc_curves.png").status_code, 200)
        self.assertEqual(client.get("/api/ml/plots/not_a_plot.png").status_code, 404)

        # Valid prediction for both models
        for model_name in ("logistic_regression", "knn"):
            resp = client.post("/api/ml/predict", json={"model_name": model_name, **self.sample_record})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["model_used"], model_name)
            self.assertIn(body["predicted_class"], (0, 1))
            self.assertAlmostEqual(body["dropout_probability"] + body["graduate_probability"], 1.0, places=5)

        # Invalid model name -> 422
        bad_model = client.post("/api/ml/predict", json={"model_name": "svm", **self.sample_record})
        self.assertEqual(bad_model.status_code, 422)

        # Out-of-range age -> 422
        bad_age = dict(self.sample_record, age=5)
        self.assertEqual(client.post("/api/ml/predict", json={"model_name": "knn", **bad_age}).status_code, 422)


if __name__ == "__main__":
    unittest.main()


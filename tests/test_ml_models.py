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
        self.assertIn("page-history", html)

        # Isolate API tests from live PostgreSQL using a temp SQLite DB
        from ml.api import _db_session_dep
        from ml.db import get_session_factory, init_db
        from ml.db_service import sync_existing_artifacts_to_db

        with tempfile.TemporaryDirectory() as tmpdir:
            test_db_url = f"sqlite:///{Path(tmpdir) / 'test_api.db'}"
            init_db(test_db_url)
            TestSession = get_session_factory(test_db_url)
            with TestSession() as s:
                sync_existing_artifacts_to_db(s)

            def override_db():
                s = TestSession()
                try:
                    yield s
                finally:
                    s.close()

            app.dependency_overrides[_db_session_dep] = override_db
            try:
                # Model info
                models_resp = client.get("/api/ml/models")
                self.assertEqual(models_resp.status_code, 200)
                models_data = models_resp.json()
                self.assertTrue(models_data["models"]["logistic_regression"]["available"])
                self.assertTrue(models_data["models"]["knn"]["available"])
                self.assertTrue(models_data["database_persistence"])
                self.assertGreaterEqual(len(models_data["versions"]), 2)

                # Metrics & Plots
                metrics_resp = client.get("/api/ml/metrics")
                self.assertEqual(metrics_resp.status_code, 200)
                metrics_data = metrics_resp.json()
                self.assertIn("Logistic Regression", metrics_data["metrics"])
                self.assertIn("KNN", metrics_data["metrics"])
                self.assertEqual(client.get("/api/ml/plots/roc_curves.png").status_code, 200)
                self.assertEqual(client.get("/api/ml/plots/not_a_plot.png").status_code, 404)

                # Valid prediction for both models + persistence + risk_level + model_version
                created_ids = []
                for model_name in ("logistic_regression", "knn"):
                    resp = client.post("/api/ml/predict", json={"model_name": model_name, **self.sample_record})
                    self.assertEqual(resp.status_code, 200)
                    body = resp.json()
                    self.assertEqual(body["model_used"], model_name)
                    self.assertIn(body["predicted_class"], (0, 1))
                    self.assertIn(body["risk_level"], ("Low Risk", "Medium Risk", "High Risk"))
                    self.assertTrue(body["model_version"])
                    self.assertAlmostEqual(body["dropout_probability"] + body["graduate_probability"], 1.0, places=5)
                    created_ids.append(body["prediction_id"])

                # Prediction history list, pagination, filters, and detail
                hist_resp = client.get("/api/ml/predictions?limit=1&offset=0")
                self.assertEqual(hist_resp.status_code, 200)
                hist_data = hist_resp.json()
                self.assertEqual(hist_data["total"], 2)
                self.assertEqual(len(hist_data["records"]), 1)

                knn_hist = client.get("/api/ml/predictions?model_name=knn").json()
                self.assertEqual(knn_hist["total"], 1)
                self.assertEqual(knn_hist["records"][0]["model_name"], "knn")

                detail_resp = client.get(f"/api/ml/predictions/{created_ids[0]}")
                self.assertEqual(detail_resp.status_code, 200)
                self.assertEqual(detail_resp.json()["id"], created_ids[0])
                self.assertIn("input_features", detail_resp.json())

                self.assertEqual(client.get("/api/ml/predictions/999999").status_code, 404)

                # Invalid model name -> 422
                bad_model = client.post("/api/ml/predict", json={"model_name": "svm", **self.sample_record})
                self.assertEqual(bad_model.status_code, 422)

                # Out-of-range age -> 422
                bad_age = dict(self.sample_record, age=5)
                self.assertEqual(client.post("/api/ml/predict", json={"model_name": "knn", **bad_age}).status_code, 422)
            finally:
                app.dependency_overrides.pop(_db_session_dep, None)
                TestSession.kw["bind"].dispose()

    def test_risk_classification_boundaries(self):
        from ml.predict import classify_risk_level

        self.assertEqual(classify_risk_level(0.0), "Low Risk")
        self.assertEqual(classify_risk_level(0.3499), "Low Risk")
        self.assertEqual(classify_risk_level(0.35), "Medium Risk")
        self.assertEqual(classify_risk_level(0.6499), "Medium Risk")
        self.assertEqual(classify_risk_level(0.65), "High Risk")
        self.assertEqual(classify_risk_level(1.0), "High Risk")
        with self.assertRaises(ValueError):
            classify_risk_level(-0.01)
        with self.assertRaises(ValueError):
            classify_risk_level(1.01)

    def test_db_models_versioning_and_idempotent_sync(self):
        from ml.db import get_database_url, get_session_factory, init_db
        from ml.db_service import (
            get_active_model_version,
            list_model_versions,
            register_model_version,
            sync_existing_artifacts_to_db,
        )

        # Password with '@' must be safely URL-encoded
        normalized = get_database_url("postgresql://user:p@ss@localhost:5432/eduguard")
        self.assertIn("postgresql+psycopg://user:p%40ss@localhost:5432/eduguard", normalized)

        with tempfile.TemporaryDirectory() as tmpdir:
            test_db_url = f"sqlite:///{Path(tmpdir) / 'test_orm.db'}"
            init_db(test_db_url)
            Session = get_session_factory(test_db_url)
            try:
                with Session() as session:
                    first_sync = sync_existing_artifacts_to_db(session)
                    second_sync = sync_existing_artifacts_to_db(session)
                    self.assertEqual(first_sync["synced_models"], 2)
                    self.assertEqual(first_sync["synced_evaluations"], 2)
                    self.assertEqual(second_sync["synced_models"], 0)
                    self.assertEqual(second_sync["synced_evaluations"], 0)

                    # Registering a new LR version deactivates the previous active LR version
                    new_mv = register_model_version(
                        session,
                        version_tag="lr-uci-test-v2",
                        model_name="logistic_regression",
                        artifact_path="models/versions/lr-uci-test-v2.joblib",
                        hyperparameters={"classifier__C": 1.0},
                        cv_roc_auc=0.91,
                        train_rows=2904,
                        activate=True,
                    )
                    active_lr = get_active_model_version(session, "logistic_regression")
                    self.assertIsNotNone(active_lr)
                    self.assertEqual(active_lr.version_tag, new_mv.version_tag)
                    lr_versions = list_model_versions(session, model_name="logistic_regression")
                    self.assertEqual(len(lr_versions), 2)
                    self.assertEqual(sum(1 for v in lr_versions if v.is_active), 1)
            finally:
                Session.kw["bind"].dispose()

    def test_training_endpoint_auth_and_concurrency_lock(self):
        import os
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from main import app
        from ml import api as ml_api

        client = TestClient(app)

        # Auth check when ML_ADMIN_TOKEN is configured
        with patch.dict(os.environ, {"ML_ADMIN_TOKEN": "secret-eval-token"}):
            unauth = client.post("/api/ml/train")
            self.assertEqual(unauth.status_code, 401)
            wrong = client.post("/api/ml/train", headers={"X-Admin-Token": "wrong"})
            self.assertEqual(wrong.status_code, 401)

            # Concurrency lock returns 409 when lock is held
            ml_api._training_lock.acquire()
            try:
                conflict = client.post("/api/ml/train", headers={"X-Admin-Token": "secret-eval-token"})
                self.assertEqual(conflict.status_code, 409)
            finally:
                ml_api._training_lock.release()

        status_resp = client.get("/api/ml/train/status")
        self.assertEqual(status_resp.status_code, 200)
        self.assertIn("status", status_resp.json())


if __name__ == "__main__":
    unittest.main()


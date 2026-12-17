import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from member4_analytics import analytics_service as service
from main import app
from member4_analytics.risk import band, select_policy
from member4_analytics.storage import save_snapshot
from member4_analytics.train import train


class Member4AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        output = Path(temporary.name)
        rng = np.random.default_rng(42)
        group = np.repeat([0, 1, 2], 100)
        achievement = np.clip(.8 - .23 * group + rng.normal(0, .1, len(group)), 0, 1)
        data = pd.DataFrame({
            "age": rng.integers(18, 35, len(group)),
            "gender": rng.choice(["Male", "Female"], len(group)),
            "scholarship": rng.choice(["Yes", "No"], len(group)),
            "academic_overall": achievement,
            "academic_recent": achievement + rng.normal(0, .08, len(group)),
            "academic_trend": rng.normal(0, .09, len(group)),
            "engagement_proxy": achievement,
            "data_source": rng.choice(["Kaggle", "UCI"], len(group)),
            "target": rng.binomial(1, .8 - achievement * .72),
        })
        source = output / "fixture.csv"
        data.to_csv(source, index=False)
        train(source, output)
        cls.addClassCleanup(cls.clear_caches)
        cls.enterClassContext(patch.object(service, "OUTPUT_DIR", output))
        cls.enterClassContext(patch.dict("os.environ", {"MEMBER4_DATABASE_URL": ""}))
        cls.clear_caches()
        cls.client = cls.enterClassContext(TestClient(app))

    @staticmethod
    def clear_caches():
        for read in (service.dataset, service.predictions, service.model_metrics, service.cv_metrics,
                     service.cluster_results, service.pca_result):
            read.cache_clear()

    def test_clustering_profiles_and_pca(self):
        clusters = self.client.get("/api/analytics/clusters").json()
        self.assertEqual(set(clusters["algorithms"]), {"K-Means", "Ward hierarchical", "Gaussian mixture"})
        for result in clusters["algorithms"].values():
            self.assertEqual(sum(row["records"] for row in result["clusters"]), clusters["sample_size"])
            self.assertTrue(all(0 <= row["dropout_rate"] <= 100 for row in result["clusters"]))
        pca = self.client.get("/api/analytics/pca")
        self.assertEqual(pca.status_code, 200)
        self.assertEqual(pca.json()["plot_size"], len(pca.json()["points"]))
        self.assertEqual(len(pca.json()["explained_variance_ratio"]), 2)
        self.assertTrue(np.isfinite([[point["pc1"], point["pc2"]] for point in pca.json()["points"]]).all())
        self.assertIn('id="pca-chart"', self.client.get("/analytics").text)

    def test_comparison_importance_and_explanation(self):
        summary = self.client.get("/api/analytics/summary").json()
        self.assertEqual(summary["record_count"], 300)
        metrics = self.client.get("/api/analytics/model-comparison").json()
        self.assertEqual({row["Model"] for row in metrics["metrics"]}, {"XGBoost", "LightGBM"})
        importance = self.client.get("/api/analytics/feature-importance").json()
        self.assertEqual(set(importance["models"]), {"xgboost", "lightgbm"})
        for name in importance["models"]:
            result = self.client.get(f"/api/analytics/explain/0?model={name}").json()
            self.assertTrue(result["available"], result)
            self.assertTrue(result["values"])
            pipeline, policy = service.load_model(service.OUTPUT_DIR / f"{name}.joblib")
            probability = pipeline.predict_proba(service.model_features(service.predictions().iloc[[0]]))[0, 1]
            self.assertAlmostEqual(result["dropout_probability"], probability)
            self.assertEqual(result["risk_level"], band(probability, policy))
            raw_score = result["base_value"] + sum(item["shap_value"] for item in result["values"])
            self.assertAlmostEqual(1 / (1 + np.exp(-raw_score)), probability, places=5)
        self.assertEqual(self.client.get("/api/analytics/explain/300").status_code, 404)
        self.assertEqual(self.client.get("/api/analytics/explain/0?model=invalid").status_code, 400)

    def test_report_formats_and_storage_handoff(self):
        with patch("member4_analytics.main.save_snapshot", return_value=True) as save:
            response = self.client.get("/api/analytics/report?format=json")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["X-Analytics-Persisted"], "true")
        exported = json.loads(save.call_args.args[0])
        self.assertNotIn("points", exported["pca"])
        self.assertTrue(all(row["available"] for row in exported["explainability"].values()))
        csv = self.client.get("/api/analytics/report?format=csv")
        self.assertIn("mean_absolute_shap_lightgbm", csv.text)
        chart = self.client.get("/api/analytics/report?format=svg")
        self.assertEqual(chart.status_code, 200, chart.text)
        self.assertEqual(ElementTree.fromstring(chart.content).tag, "{http://www.w3.org/2000/svg}svg")
        self.assertEqual(self.client.get("/api/analytics/report?format=other").status_code, 422)

    def test_validation_cutoff_boundaries(self):
        policy = select_policy([0, 1, 0, 1, 0, 1], [.05, .12, .3, .54, .64, .87])
        lower = policy["low_risk_max_exclusive"]
        upper = policy["medium_risk_max_exclusive"]
        self.assertLess(lower, upper)
        self.assertEqual(band(0, policy), "Low Risk")
        self.assertEqual(band(lower, policy), "Medium Risk")
        self.assertEqual(band(upper, policy), "High Risk")

    def test_snapshot_fingerprint_ignores_download_timestamp(self):
        with patch.dict("os.environ", {"MEMBER4_DATABASE_URL": "postgresql://localhost/member4_test"}):
            with patch("psycopg.connect") as connect:
                cursor = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
                for date in ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"):
                    payload = json.dumps({"generated_at": date, "summary": {"record_count": 300}})
                    self.assertTrue(save_snapshot(payload))
        inserts = [call.args for call in cursor.execute.call_args_list if "INSERT INTO" in call.args[0]]
        self.assertEqual(len(inserts), 2)
        self.assertIn("ON CONFLICT (fingerprint) DO NOTHING", inserts[0][0])
        self.assertEqual(inserts[0][1][0], inserts[1][1][0])
        self.assertNotEqual(inserts[0][1][1], inserts[1][1][1])


if __name__ == "__main__":
    unittest.main()

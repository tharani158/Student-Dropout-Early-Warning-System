import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException

import main
from profiling import profile_dataframe
from feature_groups import feature_groups


class ProfilingTests(unittest.TestCase):
    def test_missing_duplicates_classes_and_types(self):
        frame = pd.DataFrame({"Age": [18, 18, 20, 90, None],
                              "Target": ["Dropout", "Dropout", "Graduate", "Graduate", "Enrolled"]})
        result = profile_dataframe(frame)
        self.assertEqual(result["missing_cells"], 1)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["target_column"], "Target")
        self.assertEqual(result["feature_count"], 1)
        self.assertEqual(result["columns"][0]["type"], "numeric")
        self.assertEqual({x["label"] for x in result["class_distribution"]},
                         {"Dropout", "Graduate", "Enrolled"})

    def test_outlier_flag_and_missing_target(self):
        frame = pd.DataFrame({"Score": [1, 2, 2, 3, 100], "Outcome": ["A", "A", "B", "B", None]})
        result = profile_dataframe(frame)
        self.assertEqual(result["columns"][0]["outlier_count"], 1)
        self.assertTrue(any("outcome labels" in issue for issue in result["quality_issues"]))

    def test_real_source_feature_availability(self):
        base = Path(__file__).resolve().parents[1]
        raw = base / "data" / "raw"
        uci_path = raw / "uci_portuguese.csv"
        kaggle_path = raw / "kaggle_synthetic.csv"
        if not uci_path.exists():
            uci_path = base / "student_dropout_project_outputs" / "cleaned_uci.csv"
        if not kaggle_path.exists():
            kaggle_path = base / "student_dropout_project_outputs" / "cleaned_kaggle.csv"
        if not uci_path.exists() or not kaggle_path.exists():
            self.skipTest("Downloaded data is not stored in Git")
        uci = feature_groups(pd.read_csv(uci_path), "uci_portuguese")
        kaggle = feature_groups(pd.read_csv(kaggle_path), "kaggle_synthetic")
        self.assertEqual([len(x) for x in uci["stages"].values()], [24, 30, 36])
        self.assertEqual(sum(len(x) for x in kaggle["groups"].values()), 17)
        self.assertEqual(uci["unassigned_columns"], [])
        self.assertEqual(kaggle["unassigned_columns"], [])
        self.assertNotIn("target", [c.lower() for c in uci["stages"]["after_second_semester"]])
        self.assertNotIn("student_id", [c.lower() for c in sum(kaggle["groups"].values(), [])])


class DashboardApiTests(unittest.TestCase):
    def test_upload_autodetects_source_and_rejects_invalid_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            upload_dir = root / "uploads"
            upload_dir.mkdir()
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"datasets": [], "activities": []}), encoding="utf-8")
            frame = pd.DataFrame({"age": [20], "scholarship": ["Yes"], "cgpa": [3.1],
                                  "semester_gpa": [3.0], "attendance_rate": [86.0], "dropout": [0]})
            content = frame.to_csv(index=False).encode("utf-8")
            with patch.object(main, "UPLOAD_DIR", upload_dir), patch.object(main, "META_FILE", metadata):
                valid = main.register_dataset_upload("students.csv", "text/csv", content, source="auto")
                self.assertEqual(valid["source"], "kaggle_synthetic")
                self.assertEqual(valid["source_detection"]["method"], "schema_match")
                with self.assertRaises(main.DatasetError):
                    main.register_dataset_upload("students.xlsx", "application/octet-stream", content, source="auto")
                with self.assertRaisesRegex(main.DatasetError, "does not match"):
                    main.register_dataset_upload("students.csv", "text/csv", content, source="uci_portuguese")
                with self.assertRaises(main.DatasetError):
                    main.register_dataset_upload("students.csv", "text/html", content, source="auto")
                self.assertEqual(len(list(upload_dir.glob("*.csv"))), 1)

    def test_legacy_wrong_source_tag_is_reconciled_from_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv = root / "uci.csv"
            pd.DataFrame({"age_at_enrollment": [20], "scholarship_holder": [1],
                          "curricular_units_1st_sem_grade": [12.0],
                          "curricular_units_2nd_sem_grade": [13.0], "debtor": [0],
                          "tuition_fees_up_to_date": [1], "target": ["Graduate"]}).to_csv(csv, index=False)
            metadata = root / "metadata.json"
            metadata.write_text(json.dumps({"datasets": [{"id": "legacy", "filename": "uci.csv",
                "source": "kaggle_synthetic", "path": str(csv), "rows": 1, "columns": 7,
                "size_bytes": csv.stat().st_size, "uploaded_at": "2026-01-01T00:00:00Z",
                "validation": {"missing_cells": 0, "duplicate_rows": 0}}], "activities": []}), encoding="utf-8")
            with patch.object(main, "META_FILE", metadata):
                listed = main.list_datasets()["datasets"][0]
                self.assertEqual(listed["source"], "uci_portuguese")
                self.assertEqual(listed["source_detection"]["method"], "schema_reconciled")

    def test_summary_and_profile_use_uploaded_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv = root / "sample.csv"
            pd.DataFrame({"Age": [18, 19, 19], "Target": ["Dropout", "Graduate", "Graduate"]}).to_csv(csv, index=False)
            state = {"datasets": [{"id": "one", "filename": "sample.csv", "source": "test",
                "path": str(csv), "rows": 3, "columns": 2, "uploaded_at": "2026-01-01T00:00:00Z",
                "validation": {"missing_cells": 0, "duplicate_rows": 0}}], "activities": []}
            meta = root / "metadata.json"
            meta.write_text(json.dumps(state), encoding="utf-8")
            with patch.object(main, "META_FILE", meta), patch.dict("os.environ", {}, clear=False):
                summary = main.dashboard_summary()
                self.assertEqual(summary["total_records"], 3)
                self.assertEqual(summary["datasets"][0]["class_distribution"][0]["label"], "Graduate")
                self.assertEqual(main.dataset_profile("one")["feature_count"], 1)
                self.assertEqual(main.class_distribution("one")["classes"][1]["count"], 1)
                with self.assertRaises(HTTPException) as invalid_target:
                    main.dataset_profile("one", "unknown")
                self.assertEqual(invalid_target.exception.status_code, 422)
                with self.assertRaises(HTTPException) as missing:
                    main.dataset_profile("missing")
                self.assertEqual(missing.exception.status_code, 404)
                self.assertEqual(main.record_model_activity({"model": "Baseline", "status": "evaluated"}), {"status": "recorded"})
                self.assertEqual(main.dashboard_summary()["recent_activities"][0]["kind"], "model")


if __name__ == "__main__":
    unittest.main()

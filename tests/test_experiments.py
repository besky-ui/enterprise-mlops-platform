import tempfile
import unittest
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.experiments import default_grid, run_benchmark
from src.ingest import FEATURES
from src.split import build_manifest
from test_training import fixture


class ExperimentTests(unittest.TestCase):
    def test_grid_has_eight_combinations(self):
        grid = default_grid(pd.Series([0, 0, 0, 1]))
        self.assertEqual(grid["classifier__scale_pos_weight"], [1.0, 3.0])
        self.assertEqual(np.prod([len(values) for values in grid.values()]), 8)

    def test_benchmark_tracking_and_model_roundtrip(self):
        data = fixture()
        manifest = build_manifest(data)
        # SQLAlchemy may keep SQLite handles open until process exit on Windows.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root = Path(temp)
            try:
                table, selection = run_benchmark(
                    data, manifest, {"dataset_sha256": "test-fixture"},
                    root / "tracking", root / "models", root / "reports",
                    param_grid={
                        "classifier__max_depth": [2],
                        "classifier__learning_rate": [0.1],
                        "classifier__scale_pos_weight": [1.0],
                    },
                )
                self.assertEqual(len(table), 5)
                self.assertFalse(selection["test_evaluated"])
                self.assertNotEqual(selection["candidate"], "dummy")
                self.assertTrue((root / "reports" / "latest_selection.json").is_file())

                client = MlflowClient()
                runs = client.search_runs([selection["experiment_id"]])
                self.assertEqual(len(runs), 5)
                self.assertTrue(all(run.info.status == "FINISHED" for run in runs))
                self.assertTrue(all("val_average_precision" in run.data.metrics for run in runs))
                xgb = next(run for run in runs if run.data.tags["model_name"] == "xgboost")
                self.assertIn("cv_average_precision", xgb.data.metrics)

                predictions = pd.read_csv(
                    root / "reports" / selection["benchmark_id"] / "validation_predictions.csv"
                )
                expected = set(manifest.loc[manifest.split == "validation", "row_id"])
                self.assertEqual(set(predictions.row_id), expected)
                restored_model = mlflow.sklearn.load_model(selection["candidate_model_uri"])
                result = restored_model.predict(data[FEATURES].iloc[:2])
                self.assertEqual(len(result), 2)
            finally:
                mlflow.set_tracking_uri("sqlite:///:memory:")


if __name__ == "__main__":
    unittest.main()

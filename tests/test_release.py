import tempfile
import unittest
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from src.experiments import run_benchmark
from src.release import (
    REGISTRY_NAME, choose_threshold, evaluate_holdout, prepare, register_candidate,
)
from src.split import build_manifest
from test_training import fixture


class ReleaseTests(unittest.TestCase):
    def test_threshold_improves_f2_for_example(self):
        threshold = choose_threshold([0, 0, 1, 1], [0.1, 0.25, 0.3, 0.4])
        self.assertAlmostEqual(threshold, 0.3)

    def test_end_to_end_release_and_idempotence(self):
        data = fixture()
        metadata = {"dataset_sha256": "test-release-fixture"}
        manifest = build_manifest(data)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root = Path(temp)
            try:
                run_benchmark(
                    data, manifest, metadata, root / "tracking",
                    root / "models", root / "experiments",
                    param_grid={
                        "classifier__max_depth": [2],
                        "classifier__learning_rate": [0.1],
                        "classifier__scale_pos_weight": [1.0],
                    },
                )
                decision = prepare(
                    data, manifest, metadata, root / "experiments",
                    root / "release", root / "tracking",
                )
                self.assertEqual(decision["decision_sha256"], prepare(
                    data, manifest, metadata, root / "experiments",
                    root / "release", root / "tracking",
                )["decision_sha256"])
                scope = root / "release" / metadata["dataset_sha256"]
                self.assertFalse((scope / "test_started.json").exists())
                result = evaluate_holdout(
                    data, manifest, metadata, root / "release", root / "tracking"
                )
                self.assertEqual(result["test_rows"], 24)
                self.assertEqual(result, evaluate_holdout(
                    data, manifest, metadata, root / "release", root / "tracking"
                ))
                registered = register_candidate(
                    metadata, root / "release", root / "tracking"
                )
                again = register_candidate(metadata, root / "release", root / "tracking")
                self.assertEqual(registered, again)
                self.assertFalse(registered["deployment_approved"])
                version = MlflowClient().get_model_version_by_alias(REGISTRY_NAME, "candidate")
                self.assertEqual(str(version.version), registered["version"])
                self.assertEqual(version.tags["deployment_approved"], "false")
                self.assertEqual(len(MlflowClient().search_model_versions(
                    f"name = '{REGISTRY_NAME}'"
                )), 1)
            finally:
                mlflow.set_tracking_uri("sqlite:///:memory:")
                mlflow.set_registry_uri("sqlite:///:memory:")


if __name__ == "__main__":
    unittest.main()

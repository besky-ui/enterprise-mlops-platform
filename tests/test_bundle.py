import tempfile
import unittest
from pathlib import Path

import mlflow
from src.bundle import load_bundle, verify_bundle
from src.experiments import run_benchmark
from src.export_bundle import export
from src.ingest import FEATURES
from src.release import prepare, evaluate_holdout, register_candidate
from src.split import build_manifest
from test_training import fixture


class BundleTests(unittest.TestCase):
    def test_verified_export_and_tamper_detection(self):
        data = fixture()
        metadata = {"dataset_sha256": "test-bundle-fixture"}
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
                evaluate_holdout(data, manifest, metadata, root / "release", root / "tracking")
                register_candidate(metadata, root / "release", root / "tracking")
                bundle = root / "bundle"
                exported = export(data, manifest, metadata, root / "release", root / "tracking", bundle)
                self.assertEqual(exported["threshold"], decision["threshold"])
                self.assertFalse(exported["deployment_approved"])
                self.assertEqual(exported, export(
                    data, manifest, metadata, root / "release", root / "tracking", bundle
                ))
                pipeline, checked = load_bundle(bundle)
                self.assertEqual(checked, exported)
                self.assertEqual(len(pipeline.predict_proba(data[FEATURES].head(2))), 2)
                with (bundle / "pipeline.joblib").open("ab") as handle:
                    handle.write(b"tampered")
                with self.assertRaisesRegex(ValueError, "pipeline checksum"):
                    verify_bundle(bundle)
            finally:
                mlflow.set_tracking_uri("sqlite:///:memory:")
                mlflow.set_registry_uri("sqlite:///:memory:")


if __name__ == "__main__":
    unittest.main()

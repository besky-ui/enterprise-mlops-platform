import json
import tempfile
import unittest
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from src.bundle import (
    PIPELINE_FILE, REQUIREMENTS_FILE, file_sha256,
    load_bundle, record_sha256, verify_bundle,
)


class BundleIntegrityTests(unittest.TestCase):
    def test_loader_does_not_need_mlflow_and_rejects_manifest_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            estimator = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
            joblib.dump(estimator, path / PIPELINE_FILE)
            (path / REQUIREMENTS_FILE).write_text("scikit-learn\n", encoding="utf-8")
            manifest = {
                "bundle_format_version": 1, "threshold": 0.25,
                "pipeline_sha256": file_sha256(path / PIPELINE_FILE),
                "requirements_sha256": file_sha256(path / REQUIREMENTS_FILE),
            }
            manifest["manifest_sha256"] = record_sha256(manifest)
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            model, checked = load_bundle(path)
            self.assertEqual(checked["threshold"], 0.25)
            self.assertEqual(len(model.predict([[0]])), 1)
            manifest["threshold"] = 0.9
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest checksum"):
                verify_bundle(path)


if __name__ == "__main__":
    unittest.main()

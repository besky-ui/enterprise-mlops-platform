"""Fixture construction must never read or overwrite the registered model."""
import tempfile
import unittest
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from src.bundle import verify_bundle
from src.ci_fixture import ROOT, make_fixture_context
from src.api import create_app
from src.docker_smoke import SAMPLE
from fastapi.testclient import TestClient


class CIFixtureTests(unittest.TestCase):
    def test_fixture_isolated_and_serves_expected_score(self):
        with tempfile.TemporaryDirectory() as temp:
            context = Path(temp) / "isolated-context"
            manifest = make_fixture_context(
                context,
                classifier=RandomForestClassifier(n_estimators=4, random_state=42, n_jobs=2),
                packages=("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl"),
            )
            bundle = context / "artifacts" / "serving_bundle"
            self.assertEqual(manifest, verify_bundle(bundle))
            self.assertEqual(manifest["registry_model_version"], "ci-fixture")
            self.assertFalse(manifest["deployment_approved"])
            self.assertFalse((context / "data").exists())
            self.assertFalse((context / "tracking").exists())
            self.assertFalse((context / ".git").exists())
            key = "local-ci-test-key-not-a-secret"
            expected = float((context / "expected-score.txt").read_text())
            with TestClient(create_app(bundle, api_key=key)) as client:
                response = client.post("/v1/predict", json=SAMPLE, headers={"X-API-Key": key})
                self.assertEqual(response.status_code, 200)
                self.assertAlmostEqual(response.json()["failure_score"], expected)
                self.assertEqual(response.json()["model_version"], "ci-fixture")
                self.assertFalse(response.json()["deployment_approved"])
            with self.assertRaises(FileExistsError):
                make_fixture_context(context)

    def test_refuses_context_inside_project(self):
        with self.assertRaisesRegex(ValueError, "outside the project"):
            make_fixture_context(ROOT / "artifacts" / "serving_bundle")


if __name__ == "__main__":
    unittest.main()

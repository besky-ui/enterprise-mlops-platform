import json
import tempfile
import unittest
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.api import MAX_BATCH_SIZE, create_app
from src.bundle import PIPELINE_FILE, REQUIREMENTS_FILE, file_sha256, record_sha256

KEY = "test-only-local-key-not-for-deployment"
SAMPLE = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def make_fixture_bundle(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame([SAMPLE] * 4)
    estimator = DummyClassifier(strategy="prior")
    estimator.fit(data, [0, 0, 0, 1])
    joblib.dump(estimator, path / PIPELINE_FILE)
    (path / REQUIREMENTS_FILE).write_text("scikit-learn\n", encoding="utf-8")
    manifest = {
        "bundle_format_version": 1,
        "candidate": "dummy-test-fixture",
        "registry_model_name": "ai4i-machine-failure-classifier",
        "registry_model_version": "1",
        "dataset_sha256": "fixture-dataset",
        "decision_sha256": "fixture-decision",
        "threshold": 0.14958663284778595,
        "features": list(SAMPLE),
        "scores_are_calibrated": False,
        "deployment_approved": False,
        "purpose": "synthetic test fixture",
        "package_versions": {"scikit-learn": version("scikit-learn")},
        "pipeline_sha256": file_sha256(path / PIPELINE_FILE),
        "requirements_sha256": file_sha256(path / REQUIREMENTS_FILE),
    }
    manifest["manifest_sha256"] = record_sha256(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.path = Path(cls.temp.name) / "bundle"
        make_fixture_bundle(cls.path)
        cls.app = create_app(cls.path, api_key=KEY)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_health_and_model_info(self):
        with TestClient(self.app) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["model_loaded"])
            self.assertTrue(response.headers["X-Request-ID"])
            details = client.get("/v1/model", headers={"X-API-Key": KEY})
            self.assertEqual(details.status_code, 200)
            self.assertEqual(details.json()["model_version"], "1")

    def test_uses_frozen_threshold_not_default_predict(self):
        with TestClient(self.app) as client:
            response = client.post("/v1/predict", headers={"X-API-Key": KEY}, json=SAMPLE)
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result["failure_score"], 0.25)
            self.assertTrue(result["predicted_failure"])
            self.assertLess(result["threshold"], 0.25)
            self.assertFalse(result["scores_are_calibrated"])
            self.assertFalse(result["deployment_approved"])

    def test_authentication(self):
        with TestClient(self.app) as client:
            self.assertEqual(client.post("/v1/predict", json=SAMPLE).status_code, 401)
            self.assertEqual(client.get("/v1/model", headers={"X-API-Key": "wrong"}).status_code, 401)
            self.assertEqual(client.get("/health").status_code, 200)

    def test_input_validation(self):
        invalid = [
            {**SAMPLE, "type": "X"},
            {**SAMPLE, "machine_failure": 1},  # extra target forbidden
            {**SAMPLE, "torque_nm": -1},
            {**SAMPLE, "rotational_speed_rpm": "1551"},
            {**SAMPLE, "tool_wear_min": None},
        ]
        with TestClient(self.app) as client:
            for sample in invalid:
                response = client.post("/v1/predict", headers={"X-API-Key": KEY}, json=sample)
                self.assertEqual(response.status_code, 422)

    def test_batch_limits(self):
        with TestClient(self.app) as client:
            headers = {"X-API-Key": KEY}
            result = client.post("/v1/predict/batch", json={"inputs": [SAMPLE, SAMPLE]}, headers=headers)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(len(result.json()["predictions"]), 2)
            for count in [0, MAX_BATCH_SIZE + 1]:
                result = client.post("/v1/predict/batch", json={"inputs": [SAMPLE] * count}, headers=headers)
                self.assertEqual(result.status_code, 422)

    def test_openapi_declares_auth(self):
        with TestClient(self.app) as client:
            schema = client.get("/openapi.json").json()
            self.assertIn("security", schema["paths"]["/v1/predict"]["post"])
            self.assertEqual(schema["components"]["securitySchemes"]["APIKeyHeader"]["name"], "X-API-Key")

    def test_real_xgboost_pipeline_roundtrip(self):
        # A true XGBoost pipeline, but trained on fixture values, not the real holdout.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            path = Path(temp) / "bundle"
            make_fixture_bundle(path)
            data = pd.DataFrame([
                {**SAMPLE, "torque_nm": float(30 + i), "type": ["L", "M", "H"][i % 3]}
                for i in range(24)
            ])
            preprocessor = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["type"]),
                ("numeric", StandardScaler(), list(SAMPLE)[1:]),
            ])
            pipeline = Pipeline([
                ("preprocess", preprocessor),
                ("classifier", XGBClassifier(n_estimators=8, max_depth=2, n_jobs=2, random_state=42)),
            ])
            pipeline.fit(data, [int(i > 14) for i in range(24)])
            expected = float(pipeline.predict_proba(pd.DataFrame([SAMPLE]))[0, 1])
            joblib.dump(pipeline, path / PIPELINE_FILE)
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            manifest.pop("manifest_sha256")
            manifest["candidate"] = "xgboost"
            manifest["pipeline_sha256"] = file_sha256(path / PIPELINE_FILE)
            manifest["package_versions"]["xgboost"] = version("xgboost")
            manifest["manifest_sha256"] = record_sha256(manifest)
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with TestClient(create_app(path, api_key=KEY)) as client:
                response = client.post("/v1/predict", headers={"X-API-Key": KEY}, json=SAMPLE)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertAlmostEqual(response.json()["failure_score"], expected)
                self.assertEqual(response.json()["predicted_failure"], expected >= manifest["threshold"])

    def test_startup_fails_without_valid_key(self):
        with self.assertRaisesRegex(RuntimeError, "MLOPS_API_KEY"):
            with TestClient(create_app(self.path, api_key="")):
                pass

    def test_startup_rejects_tampered_bundle(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            path = Path(temp) / "bundle"
            make_fixture_bundle(path)
            with (path / PIPELINE_FILE).open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "pipeline checksum"):
                with TestClient(create_app(path, api_key=KEY)):
                    pass


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from monitoring.drift_exporter import exposition
from src.api import Metrics, create_app
from src.ci_fixture import make_fixture_context
from src.docker_smoke import SAMPLE
from src.drift import build_report, compare, demo_window
from src.ingest import FEATURES
from src.orchestration_core import write_json


def reference():
    rng = np.random.default_rng(42)
    n = 600
    return pd.DataFrame({
        "type": rng.choice(["L", "M", "H"], n),
        "air_temperature_k": rng.normal(300, 1.3, n),
        "process_temperature_k": rng.normal(310, 1.4, n),
        "rotational_speed_rpm": rng.integers(1300, 1700, n),
        "torque_nm": rng.normal(42, 3.5, n),
        "tool_wear_min": rng.integers(0, 200, n),
    }, columns=FEATURES)


class MonitoringTests(unittest.TestCase):
    def test_metric_histogram_and_bounded_labels(self):
        metrics = Metrics()
        metrics.record_http("/v1/predict", 200, 0.025)
        metrics.record_http("/v1/predict", 401, 0.3)
        metrics.record_http("/sensitive-unmatched-url", 404, 0.1)
        snapshot = metrics.render(True)
        self.assertIn('mlops_api_requests_total{route="/v1/predict",status="200"} 1', snapshot)
        self.assertIn('mlops_api_request_duration_seconds_bucket{route="/v1/predict",le="0.025"} 1', snapshot)
        self.assertIn('mlops_api_request_duration_seconds_bucket{route="/v1/predict",le="+Inf"} 2', snapshot)
        self.assertNotIn("sensitive-unmatched-url", snapshot)

    def test_http_metrics_count_successful_rows_and_failed_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            context = Path(temp) / "context"
            make_fixture_context(context, classifier=RandomForestClassifier(n_estimators=4, random_state=42),
                                 packages=("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl"))
            bundle = context / "artifacts" / "serving_bundle"
            key = "local-monitoring-test-secret"
            with TestClient(create_app(bundle, api_key=key)) as client:
                self.assertEqual(client.post("/v1/predict", json=SAMPLE).status_code, 401)
                self.assertEqual(client.post("/v1/predict", json=SAMPLE, headers={"X-API-Key": key}).status_code, 200)
                self.assertEqual(client.post("/v1/predict/batch", json={"inputs": [SAMPLE, SAMPLE]},
                                             headers={"X-API-Key": key}).status_code, 200)
                metrics = client.get("/metrics")
                self.assertEqual(metrics.status_code, 200)
                self.assertIn("version=0.0.4", metrics.headers["content-type"])
                self.assertIn("mlops_model_loaded 1", metrics.text)
                self.assertIn('mlops_api_requests_total{route="/v1/predict",status="401"} 1', metrics.text)
                self.assertNotIn(key, metrics.text)
                counts = [int(line.split()[-1]) for line in metrics.text.splitlines()
                          if line.startswith("mlops_inference_rows_total{")]
                self.assertEqual(sum(counts), 3)
                self.assertNotIn('route="/metrics"', client.get("/metrics").text)

    def test_drift_baseline_shift_and_validation(self):
        ref = reference()
        stable = compare(ref, ref.copy())
        self.assertTrue(all(r["psi"] < 1e-10 for r in stable))
        moved = compare(ref, demo_window(ref, "shifted"))
        self.assertTrue(any(r["status"] == "high" for r in moved))
        self.assertTrue(all(np.isfinite(r["psi"]) for r in moved))
        with self.assertRaises(ValueError):
            compare(ref, ref.assign(machine_failure=0))
        with self.assertRaises(ValueError):
            compare(ref, ref.head(10))
        constant = ref.assign(torque_nm=42.0)
        score = {r["feature"]: r["psi"] for r in compare(constant, constant.assign(torque_nm=60.0))}
        self.assertGreater(score["torque_nm"], 0.25)

    def test_exporter_fails_closed_and_exposes_only_aggregates(self):
        ref = reference()
        report = build_report(ref, demo_window(ref, "shifted"), "shifted", "fixture", "1")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "latest.json"
            self.assertIn("mlops_drift_report_ready 0", exposition(path))
            write_json(path, report)
            output = exposition(path)
            self.assertIn("mlops_drift_report_ready 1", output)
            self.assertIn('mlops_feature_drift_psi{feature="torque_nm"}', output)
            self.assertIn('mlops_drift_scenario_info{scenario="shifted"} 1', output)
            self.assertNotIn("fixture", output)
            report["features"][0]["psi"] = -1
            path.write_text(json.dumps(report), encoding="utf-8")
            invalid = exposition(path)
            self.assertIn("mlops_drift_report_ready 0", invalid)
            self.assertNotIn("mlops_feature_drift_psi{", invalid)


if __name__ == "__main__":
    unittest.main()

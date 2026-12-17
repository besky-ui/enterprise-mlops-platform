import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from src import orchestration_core as core
from src.ingest import FEATURES, TARGET
from src.split import load_or_create_split
from src.orchestration_train import prepare, train


class OrchestrationTests(unittest.TestCase):
    def test_development_training_isolated_from_holdout(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            data = pd.DataFrame([
                {"type": "M", "air_temperature_k": 298.0, "process_temperature_k": 309.0,
                 "rotational_speed_rpm": 1500, "torque_nm": 72.0 if i % 4 == 0 else 35.0,
                 "tool_wear_min": i, TARGET: int(i % 4 == 0)}
                for i in range(160)
            ], columns=FEATURES + [TARGET])
            source, splits = base / "data.csv", base / "splits"
            data.to_csv(source, index=False)
            _, original, _ = load_or_create_split(source, splits)
            hashes = {p: core.sha256(p) for p in [source, splits / "manifest.csv", splits / "metadata.json"]}
            run_id = uuid4().hex
            prepare(run_id, source, splits, base / "artifacts")
            prepared = core.run_directory(base / "artifacts", "training", run_id)
            manifest = pd.read_csv(prepared / "development_manifest.csv")
            self.assertEqual(len(manifest), 128)
            self.assertEqual(set(manifest["split"]), {"train", "validation"})
            self.assertTrue(set(manifest.source_row_id).isdisjoint(original.loc[original["split"] == "test", "row_id"]))
            train(run_id, base / "artifacts", base / "reports")
            reports = core.run_directory(base / "reports", "training", run_id)
            result = core.quality_gate(core.read_json(reports / "selection.json"))
            self.assertTrue(result["development_gate_passed"])
            self.assertFalse(result["test_evaluated"])
            self.assertFalse(result["deployment_approved"])
            self.assertEqual(hashes, {p: core.sha256(p) for p in hashes})
            self.assertFalse((base / "tracking").exists())

    def test_rejects_missing_split_and_weak_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with self.assertRaisesRegex(ValueError, "Existing DVC"):
                prepare(uuid4().hex, base / "data.csv", base / "splits", base / "artifacts")
            self.assertFalse((base / "splits").exists())
        with self.assertRaisesRegex(ValueError, "dummy baseline"):
            core.quality_gate({"evaluation_partition": "validation", "test_evaluated": False,
                               "candidate_average_precision": 0.2, "dummy_average_precision": 0.2})

    def test_batch_schema_and_hash(self):
        rows, checksum = core.read_sensor_batch(core.SAMPLE_CSV)
        self.assertEqual(len(rows), 6)
        self.assertEqual(checksum, core.sha256(core.SAMPLE_CSV))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text(",".join([*core.FEATURES, "machine_failure"]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly the six"):
                core.read_sensor_batch(path)

    def test_chunking_and_audited_output(self):
        rows, digest = core.read_sensor_batch(core.SAMPLE_CSV)
        rows = (rows * 18)[:101]
        model = {"model_version": "1", "threshold": 0.15, "deployment_approved": False}
        calls = []
        def fake_request(path, payload=None):
            calls.append(len(payload["inputs"]))
            return {"predictions": [{"failure_score": 0.3, "threshold": 0.15,
                    "model_version": "1", "predicted_failure": True,
                    "deployment_approved": False, "scores_are_calibrated": False}
                    for _ in payload["inputs"]]}, f"request-{len(calls)}"
        with patch.object(core, "request", side_effect=fake_request):
            results, ids = core.predict_batch(rows, model)
        self.assertEqual(calls, [100, 1])
        with tempfile.TemporaryDirectory() as temp:
            run_id = uuid4().hex
            summary = core.save_batch(run_id, rows, digest, model, results, ids, Path(temp))
            self.assertEqual(summary["predicted_failures"], 101)
            directory = core.run_directory(temp, "batch", run_id)
            self.assertEqual(summary["prediction_sha256"], core.sha256(directory / "predictions.csv"))
            self.assertEqual(len(pd.read_csv(directory / "predictions.csv")), 101)
            with self.assertRaises(FileExistsError):
                core.save_batch(run_id, rows, digest, model, results, ids, Path(temp))


if __name__ == "__main__":
    unittest.main()

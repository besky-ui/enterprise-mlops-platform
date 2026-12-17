import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest import FEATURES, TARGET
from src.split import build_manifest, load_or_create_split
from src.train import evaluate, train_all


def fixture():
    rng = np.random.default_rng(42)
    n = 120
    data = pd.DataFrame({
        "type": rng.choice(["L", "M", "H"], n),
        "air_temperature_k": rng.normal(298, 1, n),
        "process_temperature_k": rng.normal(309, 1, n),
        "rotational_speed_rpm": rng.normal(1450, 100, n),
        "torque_nm": rng.normal(45, 6, n),
        "tool_wear_min": rng.integers(0, 250, n),
    })
    data[TARGET] = (data["torque_nm"] > 50).astype(int)
    return data[FEATURES + [TARGET]]


class TrainingTests(unittest.TestCase):
    def test_reproducible_disjoint_partitions(self):
        data = fixture()
        manifest = build_manifest(data)
        pd.testing.assert_frame_equal(manifest, build_manifest(data))
        self.assertEqual(len(manifest), len(data))
        self.assertEqual(manifest.row_id.nunique(), len(data))
        self.assertEqual(set(manifest.split), {"train", "validation", "test"})
        self.assertEqual(manifest.split.value_counts().to_dict(),
                         {"train": 72, "validation": 24, "test": 24})

    def test_detect_changed_dataset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = fixture()
            csv = path / "data.csv"
            data.to_csv(csv, index=False)
            load_or_create_split(csv, path / "splits")
            data.loc[0, "torque_nm"] += 0.01
            data.to_csv(csv, index=False)
            with self.assertRaises(ValueError):
                load_or_create_split(csv, path / "splits")

    def test_evaluation_metrics(self):
        metrics = evaluate([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.2])
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["precision"], 0.5)

    def test_training_does_not_score_test_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = fixture()
            manifest = build_manifest(data)
            metrics, report = train_all(
                data, manifest, path / "models", path / "reports",
                {"dataset_sha256": "fixture"},
            )
            self.assertEqual(len(metrics), 4)
            self.assertFalse(report["test_evaluated"])
            self.assertNotEqual(report["candidate"], "dummy")
            predictions = pd.read_csv(path / "reports" / "validation_predictions.csv")
            expected = set(manifest.loc[manifest.split == "validation", "row_id"])
            self.assertEqual(set(predictions.row_id), expected)
            self.assertEqual(len(list((path / "models").glob("*.joblib"))), 4)


if __name__ == "__main__":
    unittest.main()

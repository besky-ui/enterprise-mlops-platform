import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.eda import analyze
from src.ingest import FEATURES, TARGET, prepare_data


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({
            "Type": ["M", "L", "H"],
            "Air temperature": [298.1, 298.2, 299.0],
            "Process temperature": [308.6, 308.7, 309.1],
            "Rotational speed": [1551, 1408, 1500],
            "Torque": [42.8, 46.3, 52.0],
            "Tool wear": [0, 3, 9],
            "UID": [1, 2, 3],
        })
        self.targets = pd.DataFrame({
            "Machine failure": [0, 0, 1],
            "TWF": [0, 0, 1],
            "HDF": [0, 0, 0],
            "PWF": [0, 0, 0],
            "OSF": [0, 0, 0],
            "RNF": [0, 0, 0],
        })

    def test_excludes_ids_and_secondary_targets(self):
        data = prepare_data(self.features, self.targets)
        self.assertEqual(list(data.columns), FEATURES + [TARGET])
        self.assertEqual(data[TARGET].tolist(), [0, 0, 1])

    def test_rejects_invalid_target(self):
        self.targets.loc[0, "Machine failure"] = 2
        with self.assertRaises(ValueError):
            prepare_data(self.features, self.targets)

    def test_rejects_missing_values(self):
        self.features.loc[0, "Torque"] = float("nan")
        with self.assertRaises(ValueError):
            prepare_data(self.features, self.targets)

    def test_rejects_misaligned_rows(self):
        with self.assertRaises(ValueError):
            prepare_data(self.features, self.targets.iloc[::-1])

    def test_generates_eda_reports(self):
        data = prepare_data(self.features, self.targets)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            report = analyze(data, path)
            self.assertEqual(report["machine_failure"], 1)
            self.assertEqual(report["no_failure"], 2)
            self.assertAlmostEqual(report["failure_rate_percent"], 33.333)
            self.assertTrue((path / "class_distribution.png").is_file())
            self.assertTrue((path / "feature_distributions.png").is_file())
            self.assertTrue((path / "data_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()

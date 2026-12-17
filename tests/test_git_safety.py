import unittest

from src.git_safety import blocked_path


class GitSafetyTests(unittest.TestCase):
    def test_generated_and_credential_paths_blocked(self):
        for path in ("data/raw/ai4i.csv", "artifacts/serving_bundle/pipeline.joblib",
                     "reports/orchestration/run.json", "tracking/mlflow.db",
                     ".venv-prefect/Scripts/python.exe", ".env.local", ".dvc/config.local",
                     "src/__pycache__/main.pyc", "private.key", "update.zip"):
            with self.subTest(path=path):
                self.assertTrue(blocked_path(path))

    def test_expected_repository_paths_allowed(self):
        for path in ("data/raw.dvc", "data/splits.dvc", "data/.gitignore",
                     "artifacts/.gitignore", "src/train.py", "examples/sensor_batch.csv",
                     ".env.example", ".github/workflows/ci.yml"):
            with self.subTest(path=path):
                self.assertFalse(blocked_path(path))


if __name__ == "__main__":
    unittest.main()

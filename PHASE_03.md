# Phase 3 — XGBoost, cross-validation and MLflow

Extract this incremental update into the Phase 2 repository root.
No prior source files are overwritten.

```powershell
python -m pip install -r requirements-experiments.txt
python -m pip freeze > requirements.txt
python -m src.experiments
python -m unittest discover -s tests -v
```

Start the local tracking UI (from the root in an activated venv):

```powershell
mlflow server --backend-store-uri sqlite:///tracking/mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Select "AI4I Machine Failure Classification".
Stop the server with Ctrl+C; the tracking database and files remain local.
The server is intended only for local use, without production authentication.
Do not expose it to networks or upload the DB/model binaries to Git.

- Reuse the Phase 2 dataset hash and 60/20/20 manifest.
- Train five models; 8 XGBoost configurations × 3 stratified CV folds = 24 fits,
  followed by refit using the best configuration on all training rows.
- The class-weight ratio is derived only from the training partition.
- Compare final fitted models on validation data at threshold 0.5.
- Log all five runs to MLflow with parameters, aggregate metrics, environment,
  dataset hash, joblib pipeline, and the CV table for XGBoost.
- Store the selected validation candidate in MLflow model format for potential
  later registration. Do not promote it or use the test set yet.
- Separate benchmark IDs preserve previous runs. Latest selection is a
  pointer updated after a complete benchmark.
- Training durations for XGBoost include tuning, unlike fixed baselines.
- Model score outputs are not necessarily calibrated probabilities.
- The random-split synthetic benchmark is not prospective validation.
- The integration test runs a smaller XGBoost grid with generated fixture
  data and verifies a real SQLite tracking run and model load.
- Only load artifacts created by this trusted project; pickled models are
  not safe for arbitrary third-party files.

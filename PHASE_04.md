# Phase 4 — Threshold selection, final holdout and Model Registry

Extract over the existing Phase 3 repository. No previous source files or
dependencies are replaced. Stop the local MLflow server with Ctrl+C first.

```powershell
python -m src.release prepare
python -m src.release evaluate
python -m src.release register
python -m unittest discover -s tests -v
```

Prepare selects the threshold that maximizes validation F2 for the already
selected model (chosen by average precision), then saves a frozen decision.
F2 gives recall additional importance, as an illustrative policy rather than
an estimated cost function. The scores are not calibrated probabilities.

Evaluate reads that frozen decision and scores the reserved test partition at
only this threshold. A persistent marker prevents a second scoring attempt
for the same dataset in this local workflow; repeat calls return the saved
result. Do not use the test result to retune models or thresholds. If the
evaluation is interrupted, inspect the marker rather than deleting it and
repeating the experiment. This local guard is not a tamper-proof audit system.

Register creates a version in MLflow Model Registry and labels it "candidate",
retaining the threshold and source lineage in tags. Candidate does not mean
production approved. The registered sklearn model still has its native
predict method; serving code must deliberately use predict_proba and the
frozen threshold rather than that default prediction threshold.

Open the locally running tracking server again (localhost only):

```powershell
mlflow server --backend-store-uri sqlite:///tracking/mlflow.db --host 127.0.0.1 --port 5000
```

In Model training, open the registry and the ai4i-machine-failure-classifier
model. The evidence records are in reports/release/<dataset-sha256>/.
Generated records and the MLflow database remain local and ignored by Git.

The model artifact is fingerprinted before testing and registration. We
load only locally generated trusted serialized models. The benchmark is
synthetic and randomly partitioned, not a prospective real-world validation.

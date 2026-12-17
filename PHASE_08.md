# Phase 08 — Prefect orchestration

Two local, independent workflows coordinate the project's existing capabilities:

1. **AI4I Development Training**: verify the frozen dataset/split, export only
   train + validation rows into a unique run folder, train four baseline
   models, evaluate validation only, and check that the candidate beats the
   dummy baseline by average precision. It never scores the test partition,
   updates the MLflow registry, exports a serving bundle or deploys a model.
2. **AI4I Batch Inference**: validate a synthetic CSV, check the identity and
   health of the running Phase 07 API, score chunks of at most 100 input rows,
   validate predictions, and store a CSV and audit summary. Temporary HTTP
   failures retry twice (5 and 10 seconds). Invalid credentials, payload and
   release mismatches do not retry. Prediction requests are idempotent reads.

A separate Python environment for Prefect protects the exact versions of the
training/serving stack. The training tasks call the original .venv Python as
a subprocess. All steps run locally; no account or Prefect Cloud is required.

## Install (PowerShell, repository root)

```powershell
py -3.11 -m venv .venv-prefect
Add-Content .git/info/exclude "`n/.venv-prefect/"
.\.venv-prefect\Scripts\python.exe -m pip install -r requirements-prefect.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_orchestration.py -v
```

The original .venv and its dependency versions are untouched. Ensure
data/raw, data/processed and data/splits are restored from DVC as needed;
the flow specifically requires the processed dataset and existing split files.

## Terminal A: local Prefect server

Run from the repository root in a new PowerShell terminal:

```powershell
$env:PREFECT_HOME = Join-Path (Get-Location) ".venv-prefect\prefect-home"
.\.venv-prefect\Scripts\prefect.exe server start --host 127.0.0.1
```

Keep this terminal running. Open http://127.0.0.1:4200.

## Terminal B: run the flows

Prefer the same project terminal that created the Docker API key in phase 07
(the variables do not automatically transfer to new PowerShell sessions).

```powershell
$env:PREFECT_HOME = Join-Path (Get-Location) ".venv-prefect\prefect-home"
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
.\.venv-prefect\Scripts\python.exe -m src.orchestration train
.\.venv-prefect\Scripts\python.exe -m src.orchestration batch
```

If the API key is no longer in that terminal, rotate and recreate the API
container before running the batch flow:

```powershell
$env:MLOPS_API_KEY = py -3.11 -c "import secrets; print(secrets.token_hex(32))"
docker compose up -d --force-recreate --wait
```

Do not print the key. The Prefect UI shows task status and local logs without
passing the API key as a flow/task parameter.

## Optional recurring batch deployment

After the two manual runs succeed:

```powershell
.\.venv-prefect\Scripts\python.exe -m src.orchestration serve
```

Creates a local deployment named local-batch-demo, with a 600-second interval.
The serving process must keep running to execute scheduled runs. In the
Prefect UI, trigger a Quick Run on that deployment or wait for its next run.
Ctrl+C normally pauses the schedule; explicitly verify in the UI before
shutting down the server. No training is scheduled automatically.

## Outputs and separation

- artifacts/orchestration/training/<run-id>/development.csv: train and
  validation only, plus checksummed snapshot and development manifest.
- development_manifest.csv maps new contiguous row IDs to original
  source_row_id, so the training worker never sees test rows.
- artifacts/orchestration/training/<run-id>/models: four baseline models.
- reports/orchestration/training/<run-id>/selection.json, validation metrics,
  validation predictions (row IDs refer to development snapshot), quality_gate.json.
- reports/orchestration/batch/<run-id>/predictions.csv and summary.json
  with input/output SHA-256, model version, release decision, request IDs and counts.

Each run uses independent directories; failed runs can leave partial folders,
and a completed batch has a summary.json. The existing model candidate and
Docker image remain unchanged. The training gate is educational and is
not a production approval or hyperparameter-optimized replacement.

The batch CSV contains six hand-written synthetic example rows, not a measured
performance dataset. Scheduled runs reuse the same input unless the example
file is replaced. No performance conclusions can be drawn from flag counts.
This is a local SQLite-backed demonstration, not a production deployment;
run outputs and Prefect database grow over time. A full platform would add
retention, protected storage, managed secrets and distributed workers.

No Prefect SDK runs were tested in the package-building environment; unit
tests and live HTTP core operations were tested independently. Validate both
flows and the deployment locally before claiming end-to-end orchestration.

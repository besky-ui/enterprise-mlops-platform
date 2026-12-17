# Phase 07 — Containerized inference

Goal: ship the same verified candidate from phase 05/06 as a standalone
Linux container. No training, MLflow server, DVC remote, test data or GPU
is needed at runtime. The model remains a synthetic demonstration candidate
and is **not** approved for production use.

## Prerequisites

- Docker Desktop running Linux containers, Docker Compose available.
- Phase 05 exported `artifacts/serving_bundle/` with its original three files.
- Phase 06 API (`src/api.py`, `src/bundle.py`, `requirements-api.txt`).
- Local Uvicorn process stopped so TCP port 8000 is free.

## Build and run from the repository root (PowerShell)

```powershell
$env:MLOPS_API_KEY = py -3.11 -c "import secrets; print(secrets.token_hex(32))"
docker compose up --build -d --wait
docker compose ps
docker compose exec api id
py -3.11 -m src.docker_smoke --expected-score 0.00023680587764829397
```

The optional reference score is from the original Windows API for the
exact sample in the smoke test. If a different model version is exported,
run without `--expected-score` or provide a fresh reference. Numerical
agreement is tested with a tolerance rather than exact bit equality.

If you want to use Swagger, open http://127.0.0.1:8000/docs and use
`Set-Clipboard -Value $env:MLOPS_API_KEY` to paste the runtime key into Authorize.
Do not publish the generated curl command, API key or docker inspect/config
output containing the secret. A new PowerShell session needs the matching
key to send authenticated requests; to rotate it, generate a new key and
re-create the container with `docker compose up -d --force-recreate --wait`.

## Troubleshooting and shutdown

```powershell
docker compose logs --tail 60 api
docker compose down
Remove-Item Env:MLOPS_API_KEY
```

Use the same PowerShell session for Compose commands. The first build may
take several minutes and require a substantial image download (the full
XGBoost Linux wheel can pull additional GPU-related dependencies even
though this service uses CPU). Do not silently change pinned ML packages.
A startup version mismatch or incompatible Windows serialized object on
Linux requires troubleshooting before deployment is accepted.

## Design and limitations

- The image contains inference code plus the verified serving bundle.
  The restricted build context excludes datasets, secrets, model tracking
  and local virtual environments.
- Python 3.11; the bundle's ML dependency versions are pinned. The base
  image tag and FastAPI/Uvicorn dependency ranges are not digest-locked.
  Full reproducibility requires locking the complete Linux build later.
- Image build checks the bundle hashes; startup additionally verifies
  runtime versions and the model schema before loading the trusted joblib.
- The container runs as UID/GID 10001 without Linux capabilities, with a
  read-only root filesystem and a small temporary filesystem.
- The key is injected at runtime, never built into the image. It is
  accessible to users with Docker administration access (environment
  inspection). A real deployment should use a dedicated secret manager.
- Only the local host can access the published port. No TLS, rate limiting
  or production authorization scheme is provided in this local demo.
- Health check establishes that the model was loaded. Smoke test checks
  real HTTP, authentication, release metadata, validation and inference.
- No volume mount is required: the image is a snapshot. Rebuild to deploy
  a different verified bundle. Only use trusted joblib artifacts.

The smoke test uses fixed sample inputs, not the reserved test partition.

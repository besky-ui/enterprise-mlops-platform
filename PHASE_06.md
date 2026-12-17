# Phase 6 — FastAPI model serving

Extract into the existing Phase 5 repository. No previous files are replaced.

```powershell
python -m pip install -r requirements-api.txt
python -m pip check
python -m pip freeze > requirements.txt
python -m unittest discover -s tests -v
```

Run the localhost-only demo API using the current PowerShell process:

```powershell
$env:MLOPS_API_KEY = python -c "import secrets; print(secrets.token_hex(32))"
Set-Clipboard -Value $env:MLOPS_API_KEY
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

The key is copied to the clipboard. Do not commit it, share it, or paste it into chat.
Open http://127.0.0.1:8000/docs, click Authorize, and paste that key.
Use POST /v1/predict with:

```json
{
  "type": "M",
  "air_temperature_k": 298.1,
  "process_temperature_k": 308.6,
  "rotational_speed_rpm": 1551,
  "torque_nm": 42.8,
  "tool_wear_min": 0
}
```

GET /health is unprotected. All model metadata and prediction endpoints need
X-API-Key. Batch requests use {"inputs": [<sample>, <sample>]} (1–100 samples).
HTTP 401 = missing or invalid key, HTTP 422 = invalid input, HTTP 500 =
unexpected server failure. API responses include an X-Request-ID header;
logs contain only method, route template, status, duration and request ID.

The startup verifies checksums, metadata, feature schema and recorded runtime
dependency versions and loads the locally trusted joblib pipeline once.
Inference explicitly uses predict_proba and the frozen threshold, not the
model's default predict method. Uncalibrated scores are NOT probabilities
of actual failures. Bounds are broad numerical sanity checks, not validated
industrial operating ranges. The batch limit is not a network request size
limit. This localhost demo has no TLS, multi-user authorization, request size
limit, or rate limiting. Do not expose it externally. No training data or
MLflow database is needed at serving time.

Stop the server with Ctrl+C.

# Match the Python minor used to export the Windows serving bundle.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    MLOPS_BUNDLE_DIR=/app/artifacts/serving_bundle

WORKDIR /app

# XGBoost's Linux wheels require the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 mlops \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin mlops

# Install the exported exact ML dependency versions; cache the layer
# independently of the serialized model and application code.
COPY requirements-api.txt /app/requirements-api.txt
COPY artifacts/serving_bundle/requirements-serving.txt /app/artifacts/serving_bundle/requirements-serving.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    -r /app/artifacts/serving_bundle/requirements-serving.txt \
    -r /app/requirements-api.txt \
    && python -m pip check

# Only the inference code and the trusted, local candidate are shipped.
COPY src/__init__.py src/api.py src/bundle.py /app/src/
COPY artifacts/serving_bundle/manifest.json artifacts/serving_bundle/pipeline.joblib /app/artifacts/serving_bundle/

# Fail the build early if any bundled bytes have changed since export.
# Unpickling and strict version checks take place at application startup.
RUN python -c "from pathlib import Path; from src.bundle import verify_bundle; m=verify_bundle(Path('/app/artifacts/serving_bundle')); print('Verified model version:', m['registry_model_version'])"

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=3 CMD ["python", "-c", "import json, urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)); assert r.get('status') == 'ok' and r.get('model_loaded') is True"]

# Listen inside the isolated container; Compose restricts host access to localhost.
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

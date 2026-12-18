"""Local synthetic predictive-maintenance REST API, independent of MLflow."""
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from src.bundle import load_bundle, verify_bundle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = ROOT / "artifacts" / "serving_bundle"
MAX_BATCH_SIZE = 100

# Local JSON request logs: no API keys, request bodies or query strings.
logger = logging.getLogger("mlops.api")
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)
logger.propagate = False


def log_event(event: str, **fields):
    logger.info(json.dumps({"event": event, **fields}, separators=(",", ":")))


class Metrics:
    """Bounded, thread-safe Prometheus text exposition for this single-worker API.

    Only known route templates and status codes are labels. No payloads, API
    keys, request IDs, client identifiers, or per-sample scores are retained.
    """
    ROUTES = ("/v1/model", "/v1/predict", "/v1/predict/batch")
    BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}
        self.histograms = {route: {"count": 0, "sum": 0.0, "buckets": [0] * len(self.BUCKETS)}
                           for route in self.ROUTES}
        self.flagged = 0
        self.not_flagged = 0

    def record_http(self, route, status, elapsed):
        if route not in self.ROUTES:
            return
        with self.lock:
            key = (route, int(status))
            self.requests[key] = self.requests.get(key, 0) + 1
            hist = self.histograms[route]
            hist["count"] += 1
            hist["sum"] += elapsed
            for i, boundary in enumerate(self.BUCKETS):
                if elapsed <= boundary:
                    hist["buckets"][i] += 1

    def record_predictions(self, predictions):
        positives = sum(p.predicted_failure for p in predictions)
        with self.lock:
            self.flagged += positives
            self.not_flagged += len(predictions) - positives

    def render(self, model_loaded):
        with self.lock:
            lines = [
                "# HELP mlops_model_loaded Whether the local model is loaded.",
                "# TYPE mlops_model_loaded gauge",
                f"mlops_model_loaded {int(model_loaded)}",
                "# HELP mlops_api_requests_total Completed requests to tracked API routes.",
                "# TYPE mlops_api_requests_total counter",
            ]
            for (route, status), count in sorted(self.requests.items()):
                lines.append(f'mlops_api_requests_total{{route="{route}",status="{status}"}} {count}')
            lines += [
                "# HELP mlops_api_request_duration_seconds Request processing time, including validation and auth.",
                "# TYPE mlops_api_request_duration_seconds histogram",
            ]
            for route, hist in self.histograms.items():
                for boundary, count in zip(self.BUCKETS, hist["buckets"]):
                    lines.append(f'mlops_api_request_duration_seconds_bucket{{route="{route}",le="{boundary:g}"}} {count}')
                lines.extend([
                    f'mlops_api_request_duration_seconds_bucket{{route="{route}",le="+Inf"}} {hist["count"]}',
                    f'mlops_api_request_duration_seconds_sum{{route="{route}"}} {hist["sum"]:.12g}',
                    f'mlops_api_request_duration_seconds_count{{route="{route}"}} {hist["count"]}',
                ])
            lines += [
                "# HELP mlops_inference_rows_total Successfully scored sensor rows by predicted decision.",
                "# TYPE mlops_inference_rows_total counter",
                f'mlops_inference_rows_total{{decision="flagged"}} {self.flagged}',
                f'mlops_inference_rows_total{{decision="not_flagged"}} {self.not_flagged}',
            ]
            return "\n".join(lines) + "\n"


class SensorInput(BaseModel):
    """Six inference-time feature values; broad numerical sanity checks only."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["L", "M", "H"]
    air_temperature_k: Annotated[float, Field(strict=True, gt=0, le=1000, allow_inf_nan=False)]
    process_temperature_k: Annotated[float, Field(strict=True, gt=0, le=1000, allow_inf_nan=False)]
    rotational_speed_rpm: Annotated[int, Field(strict=True, ge=0, le=1000000)]
    torque_nm: Annotated[float, Field(strict=True, ge=0, le=1000000, allow_inf_nan=False)]
    tool_wear_min: Annotated[int, Field(strict=True, ge=0, le=10000000)]


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inputs: Annotated[list[SensorInput], Field(min_length=1, max_length=MAX_BATCH_SIZE)]


class Prediction(BaseModel):
    failure_score: float
    predicted_failure: bool
    threshold: float
    model_version: str
    scores_are_calibrated: Literal[False] = False
    deployment_approved: Literal[False] = False


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    algorithm: str
    threshold: float
    dataset_sha256: str
    decision_sha256: str
    scores_are_calibrated: Literal[False] = False
    deployment_approved: Literal[False] = False
    purpose: str


class InferenceService:
    """Load/validate a trusted, pinned bundle and reuse its fitted pipeline."""

    def __init__(self, bundle_dir: Path):
        manifest = verify_bundle(bundle_dir)
        if manifest["features"] != list(SensorInput.model_fields):
            raise ValueError("Bundle feature schema does not match the API contract.")
        if manifest["deployment_approved"] is not False:
            raise ValueError("This service expects a demonstration-only candidate.")
        if manifest["scores_are_calibrated"] is not False:
            raise ValueError("This API expects uncalibrated model scores.")
        for package, expected in manifest["package_versions"].items():
            try:
                installed = version(package)
            except PackageNotFoundError as exc:
                raise ValueError(f"Missing runtime dependency: {package}") from exc
            if installed != expected:
                raise ValueError(f"Runtime dependency mismatch: {package}={installed}, expected {expected}.")
        pipeline, verified = load_bundle(bundle_dir)
        if verified != manifest:
            raise ValueError("Serving bundle changed during startup.")
        if set(pipeline.classes_) != {0, 1} or len(pipeline.classes_) != 2:
            raise ValueError("Bundle requires the expected binary classes.")
        if list(pipeline.feature_names_in_) != manifest["features"]:
            raise ValueError("Loaded pipeline feature names do not match the manifest.")
        self.pipeline = pipeline
        self.manifest = manifest
        self.threshold = float(manifest["threshold"])
        self.lock = threading.Lock()
        self.positive_index = list(pipeline.classes_).index(1)

    def model_info(self) -> ModelInfo:
        return ModelInfo(
            model_name=self.manifest["registry_model_name"],
            model_version=self.manifest["registry_model_version"],
            algorithm=self.manifest["candidate"],
            threshold=self.threshold,
            dataset_sha256=self.manifest["dataset_sha256"],
            decision_sha256=self.manifest["decision_sha256"],
            purpose=self.manifest["purpose"],
        )

    def predict(self, samples: list[SensorInput]) -> list[Prediction]:
        frame = pd.DataFrame(
            [sample.model_dump() for sample in samples],
            columns=self.manifest["features"],
        )
        # A single model instance is reused. Serialize calls to the underlying
        # estimator so parallel requests cannot interfere with native threads.
        with self.lock:
            scores = np.asarray(self.pipeline.predict_proba(frame))[:, self.positive_index]
        if len(scores) != len(samples) or not np.isfinite(scores).all() or not (
            (0 <= scores) & (scores <= 1)
        ).all():
            raise ValueError("Estimator returned invalid scores.")
        return [
            Prediction(
                failure_score=float(score),
                # Do NOT call pipeline.predict(), which uses its default
                # decision rule instead of the frozen F2-optimized threshold.
                predicted_failure=bool(float(score) >= self.threshold),
                threshold=self.threshold,
                model_version=self.manifest["registry_model_version"],
            )
            for score in scores
        ]


def create_app(bundle_dir: Path | None = None, api_key: str | None = None) -> FastAPI:
    """App factory; the model is loaded only during startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        key = api_key if api_key is not None else os.getenv("MLOPS_API_KEY", "")
        if len(key) < 16:
            raise RuntimeError("Set MLOPS_API_KEY to a secret of at least 16 characters before startup.")
        location = bundle_dir or Path(os.getenv("MLOPS_BUNDLE_DIR", str(DEFAULT_BUNDLE_DIR)))
        app.state.service = InferenceService(Path(location))
        app.state.api_key = key
        log_event(
            "model_loaded",
            model=app.state.service.manifest["registry_model_name"],
            version=app.state.service.manifest["registry_model_version"],
            threshold=app.state.service.threshold,
        )
        try:
            yield
        finally:
            app.state.service = None
            app.state.api_key = None

    app = FastAPI(
        title="Enterprise MLOps – Machine Failure API",
        version="1.0.0",
        description="Synthetic portfolio demonstration. Scores are uncalibrated and the candidate is not production approved.",
        lifespan=lifespan,
    )
    telemetry = Metrics()
    header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Local demo API key")

    def authenticate(request: Request, supplied: Annotated[str | None, Security(header)]):
        expected = request.app.state.api_key
        if supplied is None or not secrets.compare_digest(supplied.encode(), expected.encode()):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = secrets.token_hex(16)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Avoid leaking stack traces, data, or secrets in HTTP responses.
            log_event("internal_error", request_id=request_id, error_type=type(exc).__name__)
            response = JSONResponse({"detail": "Internal inference service error."}, status_code=500)
        response.headers["X-Request-ID"] = request_id
        route = request.scope.get("route")
        route_path = getattr(route, "path", "<unmatched>")
        elapsed = time.perf_counter() - start
        telemetry.record_http(route_path, response.status_code, elapsed)
        if route_path == "/metrics":
            return response
        log_event(
            "http_request",
            request_id=request_id,
            method=request.method,
            route=route_path,
            status=response.status_code,
            duration_ms=round(elapsed * 1000, 3),
        )
        return response

    @app.get("/health", tags=["Operations"])
    def health(request: Request):
        return {"status": "ok", "model_loaded": request.app.state.service is not None}

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request):
        # Local operational endpoint; aggregate values only. Do not expose this
        # or the monitoring stack publicly in a real deployment.
        return Response(telemetry.render(request.app.state.service is not None),
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/v1/model", response_model=ModelInfo, tags=["Model"])
    def model(request: Request, _: Annotated[None, Security(authenticate)]):
        return request.app.state.service.model_info()

    @app.post("/v1/predict", response_model=Prediction, tags=["Inference"])
    def predict(input_data: SensorInput, request: Request, _: Annotated[None, Security(authenticate)]):
        predictions = request.app.state.service.predict([input_data])
        telemetry.record_predictions(predictions)
        return predictions[0]

    @app.post("/v1/predict/batch", response_model=BatchPrediction, tags=["Inference"])
    def batch(input_data: BatchInput, request: Request, _: Annotated[None, Security(authenticate)]):
        predictions = request.app.state.service.predict(input_data.inputs)
        telemetry.record_predictions(predictions)
        return BatchPrediction(predictions=predictions)

    return app


app = create_app()

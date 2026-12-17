"""Standard-library operations for the Prefect controller (no training imports)."""
import csv
import hashlib
import io
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts" / "serving_bundle"
SAMPLE_CSV = ROOT / "examples" / "sensor_batch.csv"
FEATURES = ("type", "air_temperature_k", "process_temperature_k",
            "rotational_speed_rpm", "torque_nm", "tool_wear_min")
BASE_URL = "http://127.0.0.1:8000"


class TransientAPIError(RuntimeError):
    """An idempotent API read or prediction can be retried."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run_directory(root, category, run_id):
    require(category in {"training", "batch"}, "Invalid workflow category.")
    require(UUID(run_id).hex == run_id, "Invalid run identifier.")
    return Path(root) / "orchestration" / category / run_id


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verified_manifest(bundle=BUNDLE):
    record = read_json(Path(bundle) / "manifest.json")
    payload = {k: v for k, v in record.items() if k != "manifest_sha256"}
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(checksum == record["manifest_sha256"], "Local serving manifest checksum mismatch.")
    require(record["bundle_format_version"] == 1 and tuple(record["features"]) == FEATURES,
            "Unsupported bundle schema.")
    require(record["deployment_approved"] is False and record["scores_are_calibrated"] is False,
            "Expected an uncalibrated demonstration candidate.")
    require(0 <= record["threshold"] <= 1, "Invalid release threshold.")
    return record


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(path, payload=None, authenticated=True):
    headers = {"Accept": "application/json"}
    if authenticated:
        key = os.environ.get("MLOPS_API_KEY", "")
        require(len(key) >= 16, "Set the matching MLOPS_API_KEY in this shell.")
        headers["X-API-Key"] = key
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = Request(BASE_URL + path,
                  data=None if payload is None else json.dumps(payload).encode(),
                  headers=headers)
    try:
        # Do not send even localhost traffic through a configured proxy.
        with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=20) as response:
            status = response.status
            result = json.load(response)
            request_id = response.headers.get("X-Request-ID")
    except HTTPError as exc:
        code = exc.code
        if code == 429 or 500 <= code <= 599:
            raise TransientAPIError(f"Temporary API HTTP {code} at {path}.") from None
        raise ValueError(f"API HTTP {code} at {path}; check credentials or payload.") from None
    except (URLError, TimeoutError, ConnectionError):
        raise TransientAPIError(f"Local API temporarily unavailable at {path}.") from None
    require(status == 200 and bool(request_id), "Unexpected API response or missing request ID.")
    return result, request_id


def check_service(manifest):
    health, _ = request("/health", authenticated=False)
    if health.get("status") != "ok" or health.get("model_loaded") is not True:
        raise TransientAPIError("Model is not ready.")
    model, _ = request("/v1/model")
    expected = {
        "model_name": manifest["registry_model_name"],
        "model_version": str(manifest["registry_model_version"]),
        "algorithm": manifest["candidate"],
        "threshold": manifest["threshold"],
        "dataset_sha256": manifest["dataset_sha256"],
        "decision_sha256": manifest["decision_sha256"],
        "scores_are_calibrated": False,
        "deployment_approved": False,
    }
    require(all(model.get(k) == v for k, v in expected.items()), "Deployed release differs from local manifest.")
    return expected


def read_sensor_batch(path):
    raw = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    require(tuple(reader.fieldnames or ()) == FEATURES, "CSV requires exactly the six model features; no labels or IDs.")
    rows = []
    for line, row in enumerate(reader, 2):
        require(None not in row and all(v is not None for v in row.values()), f"Malformed CSV row {line}.")
        try:
            item = {
                "type": row["type"],
                "air_temperature_k": float(row["air_temperature_k"]),
                "process_temperature_k": float(row["process_temperature_k"]),
                "rotational_speed_rpm": int(row["rotational_speed_rpm"]),
                "torque_nm": float(row["torque_nm"]),
                "tool_wear_min": int(row["tool_wear_min"]),
            }
        except (TypeError, ValueError):
            raise ValueError(f"Invalid number in CSV row {line}.") from None
        require(item["type"] in {"L", "M", "H"}, f"Invalid product type on row {line}.")
        require(all(math.isfinite(item[k]) for k in FEATURES[1:]), f"Non-finite value on row {line}.")
        require(0 < item["air_temperature_k"] <= 1000 and 0 < item["process_temperature_k"] <= 1000
                and 0 <= item["rotational_speed_rpm"] <= 1000000
                and 0 <= item["torque_nm"] <= 1000000 and 0 <= item["tool_wear_min"] <= 10000000,
                f"Sensor value outside API bounds on row {line}.")
        rows.append(item)
        require(len(rows) <= 1000, "Demo batch limit is 1000 rows.")
    require(bool(rows), "Empty input batch.")
    return rows, hashlib.sha256(raw).hexdigest()


def predict_batch(rows, model):
    results = []
    request_ids = []
    for offset in range(0, len(rows), 100):
        chunk = rows[offset:offset + 100]
        response, request_id = request("/v1/predict/batch", payload={"inputs": chunk})
        predictions = response["predictions"]
        require(len(predictions) == len(chunk), "Prediction count mismatch.")
        for pred in predictions:
            score = pred["failure_score"]
            require(isinstance(score, (int, float)) and not isinstance(score, bool)
                    and math.isfinite(score) and 0 <= score <= 1, "Invalid prediction score.")
            require(pred["threshold"] == model["threshold"]
                    and pred["model_version"] == model["model_version"]
                    and pred["predicted_failure"] is (score >= model["threshold"])
                    and pred["scores_are_calibrated"] is False
                    and pred["deployment_approved"] is False, "Prediction does not match release contract.")
            results.append(pred)
        request_ids.append(request_id)
    return results, request_ids


def save_batch(run_id, rows, input_hash, model, predictions, request_ids, report_root=ROOT / "reports"):
    directory = run_directory(report_root, "batch", run_id)
    require(len(rows) == len(predictions) and len(rows) > 0, "Cannot save partial batch.")
    directory.mkdir(parents=True, exist_ok=False)
    csv_path = directory / "predictions.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    fields = ["input_row", *FEATURES, "failure_score", "predicted_failure", "threshold", "model_version"]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (row, pred) in enumerate(zip(rows, predictions), 1):
            writer.writerow({"input_row": index, **row, **{key: pred[key] for key in fields[-4:]}})
    temporary.replace(csv_path)
    summary = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": input_hash,
        "prediction_sha256": sha256(csv_path),
        "rows": len(rows),
        "predicted_failures": sum(p["predicted_failure"] for p in predictions),
        "request_ids": request_ids,
        "model": model,
        "note": "Synthetic batch inputs; predicted failure counts are not measured performance.",
    }
    write_json(directory / "summary.json", summary)
    return summary


def quality_gate(selection):
    require(selection["evaluation_partition"] == "validation" and selection["test_evaluated"] is False,
            "Training must not evaluate the reserved test partition.")
    candidate = selection["candidate_average_precision"]
    dummy = selection["dummy_average_precision"]
    require(math.isfinite(candidate) and math.isfinite(dummy) and 0 <= dummy < candidate <= 1,
            "Development candidate failed to outperform the dummy baseline.")
    return {"development_gate_passed": True, "candidate": selection["candidate"],
            "validation_average_precision": candidate, "dummy_average_precision": dummy,
            "dataset_sha256": selection["dataset_sha256"], "test_evaluated": False,
            "registered": False, "deployment_approved": False}

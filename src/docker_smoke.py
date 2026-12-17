"""Exercise the running HTTP API against the exported release, without training."""
import argparse
import json
import math
import os
import secrets
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"
MANIFEST = Path(__file__).resolve().parents[1] / "artifacts" / "serving_bundle" / "manifest.json"
SAMPLE = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def request(path, *, key=None, payload=None, expected=200):
    headers = {"Accept": "application/json"}
    if key is not None:
        headers["X-API-Key"] = key
    if payload is not None:
        headers["Content-Type"] = "application/json"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(BASE_URL + path, data=data, headers=headers)
    try:
        with urlopen(req, timeout=20) as response:
            status = response.status
            body = response.read()
            request_id = response.headers.get("X-Request-ID")
    except HTTPError as exc:
        status = exc.code
        body = exc.read()
        request_id = exc.headers.get("X-Request-ID")
    except URLError as exc:
        raise RuntimeError(f"API unreachable at {BASE_URL}; check docker compose ps and logs.") from exc
    require(status == expected, f"{path}: expected HTTP {expected}, got HTTP {status}.")
    require(bool(request_id), f"{path}: missing X-Request-ID.")
    return json.loads(body)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_prediction(prediction, manifest):
    score = prediction["failure_score"]
    threshold = manifest["threshold"]
    require(isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and 0 <= score <= 1, "Invalid failure score.")
    require(prediction["threshold"] == threshold, "Prediction threshold mismatch.")
    require(prediction["model_version"] == str(manifest["registry_model_version"]),
            "Prediction model version mismatch.")
    require(prediction["predicted_failure"] is (score >= threshold),
            "Decision is inconsistent with the frozen threshold.")
    require(prediction["scores_are_calibrated"] is False, "Unexpected calibration claim.")
    require(prediction["deployment_approved"] is False, "Unexpected production approval.")
    return float(score)


def smoke(key, manifest, expected_score=None):
    health = request("/health")
    require(health.get("status") == "ok" and health.get("model_loaded") is True,
            "Model is not ready.")
    print("PASS: health and model readiness")

    request("/v1/predict", payload=SAMPLE, expected=401)
    request("/v1/model", key=secrets.token_hex(32), expected=401)
    print("PASS: missing and invalid credentials rejected")

    info = request("/v1/model", key=key)
    expected_info = {
        "model_name": manifest["registry_model_name"],
        "model_version": str(manifest["registry_model_version"]),
        "algorithm": manifest["candidate"],
        "threshold": manifest["threshold"],
        "dataset_sha256": manifest["dataset_sha256"],
        "decision_sha256": manifest["decision_sha256"],
        "scores_are_calibrated": False,
        "deployment_approved": False,
    }
    for field, value in expected_info.items():
        require(info.get(field) == value, f"Model metadata mismatch: {field}.")
    print("PASS: deployed release metadata matches local manifest")

    single = request("/v1/predict", key=key, payload=SAMPLE)
    score = check_prediction(single, manifest)
    if expected_score is not None:
        require(math.isclose(score, expected_score, rel_tol=1e-4, abs_tol=1e-7),
                f"Windows/Linux prediction mismatch: got {score:.12g}, expected {expected_score:.12g}.")
        print("PASS: Windows/Linux reference prediction agrees within tolerance")
    print("PASS: single prediction and threshold")

    batch = request("/v1/predict/batch", key=key, payload={"inputs": [SAMPLE, SAMPLE]})
    predictions = batch["predictions"]
    require(len(predictions) == 2, "Unexpected batch size.")
    for result in predictions:
        batch_score = check_prediction(result, manifest)
        require(math.isclose(batch_score, score, rel_tol=1e-5, abs_tol=1e-8),
                "Batch score differs from single score.")
    print("PASS: batch prediction agrees with single prediction")

    request("/v1/predict", key=key, payload={**SAMPLE, "type": "invalid"}, expected=422)
    request("/v1/predict/batch", key=key, payload={"inputs": []}, expected=422)
    print("PASS: invalid payloads rejected")
    print("\nDEPLOYMENT SMOKE TEST PASSED")
    print(f"Model: {info['model_name']} v{info['model_version']}")
    print(f"Failure score: {score:.12g}")
    print(f"Decision threshold: {single['threshold']:.12g}")
    print(f"Predicted failure: {single['predicted_failure']}")
    print("Production approved: False (synthetic portfolio demo)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-score", type=float,
                        help="Optional score from the same sample on the original Windows API.")
    args = parser.parse_args()
    key = os.environ.get("MLOPS_API_KEY", "")
    if len(key) < 16:
        parser.exit(1, "Set MLOPS_API_KEY in this PowerShell session before testing.\n")
    if args.expected_score is not None and not 0 <= args.expected_score <= 1:
        parser.exit(1, "Expected score must lie between 0 and 1.\n")
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        smoke(key, manifest, args.expected_score)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, RuntimeError) as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

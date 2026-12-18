"""Generate a bounded amount of local synthetic API traffic for Grafana."""
import argparse
import time
from urllib.request import urlopen

from src.orchestration_core import (
    SAMPLE_CSV, read_sensor_batch, verified_manifest, check_service, predict_batch,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.requests <= 200:
        parser.error("--requests must be between 1 and 200.")
    rows, _ = read_sensor_batch(SAMPLE_CSV)
    model = check_service(verified_manifest())
    total = flagged = 0
    for i in range(args.requests):
        predictions, _ = predict_batch(rows, model)
        total += len(predictions)
        flagged += sum(p["predicted_failure"] for p in predictions)
        time.sleep(0.5)
    with urlopen("http://127.0.0.1:8000/metrics", timeout=10) as response:
        metrics = response.read().decode("utf-8")
    for required in ("mlops_model_loaded 1", "mlops_api_requests_total", "mlops_api_request_duration_seconds_bucket",
                     "mlops_inference_rows_total"):
        if required not in metrics:
            raise RuntimeError(f"Missing metric: {required}")
    print(f"PASS: {args.requests} batch requests, {total} sensor rows, {flagged} flagged predictions.")
    print("Metrics available at http://127.0.0.1:8000/metrics (aggregate only).")


if __name__ == "__main__":
    main()

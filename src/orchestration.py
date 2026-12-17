"""Prefect 3 controller for reproducible training and local batch inference."""
import argparse
import os
import subprocess
from uuid import uuid4

from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE

from src import orchestration_core as core

ROOT = core.ROOT


def worker(step, run_id):
    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    core.require(python.is_file(), "Original ML virtual environment .venv not found.")
    # Keep controller settings and runtime API credentials out of the training subprocess.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PREFECT_") and k != "MLOPS_API_KEY"}
    env["PYTHONUNBUFFERED"] = "1"
    completed = subprocess.run([str(python), "-m", "src.orchestration_train", step, run_id],
                               cwd=ROOT, env=env, check=False, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
    if completed.stdout.strip():
        get_run_logger().info(completed.stdout.strip())
    if completed.returncode != 0:
        get_run_logger().error(completed.stderr.strip() or "Training worker failed.")
        raise RuntimeError(f"Training worker exited with code {completed.returncode}.")


@task(name="Verify snapshot and isolate development data", cache_policy=NO_CACHE, persist_result=False)
def prepare_task(run_id):
    worker("prepare", run_id)
    return run_id


@task(name="Train four baseline models and evaluate validation", cache_policy=NO_CACHE, persist_result=False)
def train_task(run_id):
    worker("train", run_id)
    return run_id


@task(name="Development quality gate", cache_policy=NO_CACHE, persist_result=False)
def gate_task(run_id):
    path = core.run_directory(ROOT / "reports", "training", run_id)
    selection = core.read_json(path / "selection.json")
    report = core.quality_gate(selection)
    core.write_json(path / "quality_gate.json", report)
    get_run_logger().info("Validation AP %.4f, dummy AP %.4f; no deployment approval.",
                          report["validation_average_precision"], report["dummy_average_precision"])
    return report


@flow(name="AI4I Development Training", persist_result=False)
def training_flow():
    run_id = uuid4().hex
    get_run_logger().info("Development run: %s", run_id)
    result = gate_task(train_task(prepare_task(run_id)))
    get_run_logger().info("Reports: reports/orchestration/training/%s", run_id)
    return result


def retry_transient(_task, _task_run, state):
    try:
        state.result()
    except core.TransientAPIError:
        return True
    except Exception:
        return False
    return False


@task(name="Read and validate synthetic sensor CSV", cache_policy=NO_CACHE, persist_result=False)
def read_batch_task():
    return core.read_sensor_batch(core.SAMPLE_CSV)


@task(name="Health and release lineage check", retries=2, retry_delay_seconds=[5, 10],
      retry_condition_fn=retry_transient, cache_policy=NO_CACHE, persist_result=False)
def service_task():
    return core.check_service(core.verified_manifest())


@task(name="Request batch inference", retries=2, retry_delay_seconds=[5, 10],
      retry_condition_fn=retry_transient, cache_policy=NO_CACHE, persist_result=False)
def predict_task(rows, model):
    return core.predict_batch(rows, model)


@task(name="Persist predictions and audit summary", cache_policy=NO_CACHE, persist_result=False)
def save_batch_task(run_id, rows, input_hash, model, predictions, request_ids):
    result = core.save_batch(run_id, rows, input_hash, model, predictions, request_ids)
    get_run_logger().info("Scored %s rows; %s flagged. Reports: reports/orchestration/batch/%s",
                          result["rows"], result["predicted_failures"], run_id)
    return result


@flow(name="AI4I Batch Inference", persist_result=False)
def batch_flow():
    run_id = uuid4().hex
    rows, input_hash = read_batch_task()
    model = service_task()
    predictions, request_ids = predict_task(rows, model)
    return save_batch_task(run_id, rows, input_hash, model, predictions, request_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "batch", "serve"])
    args = parser.parse_args()
    # Intentionally refuse to send workflow metadata to a cloud or shared server.
    core.require(os.environ.get("PREFECT_API_URL") == "http://127.0.0.1:4200/api",
                 "Set PREFECT_API_URL=http://127.0.0.1:4200/api first.")
    if args.mode == "train":
        training_flow()
    elif args.mode == "batch":
        batch_flow()
    else:
        core.require(len(os.environ.get("MLOPS_API_KEY", "")) >= 16, "Set the matching runtime API key.")
        batch_flow.serve(name="local-batch-demo", interval=600, pause_on_shutdown=True,
                         tags=["local", "synthetic", "inference"])


if __name__ == "__main__":
    main()

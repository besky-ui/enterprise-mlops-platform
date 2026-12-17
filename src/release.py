"""Freeze a validation threshold, evaluate the holdout once, and register a candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import precision_recall_curve

from src.experiments import REPORT_DIR as EXPERIMENT_DIR, TRACKING_DIR, configure_tracking
from src.ingest import FEATURES, MODEL_PATH, TARGET
from src.split import SPLIT_DIR, load_or_create_split
from src.train import evaluate

ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = ROOT / "reports" / "release"
REGISTRY_NAME = "ai4i-machine-failure-classifier"


def canonical_sha256(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_json(path, obj, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as out:
        json.dump(obj, out, indent=2)
        out.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def choose_threshold(y_true, scores):
    """Maximize validation F2; ties prefer precision, then higher threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    denominator = 4 * precision + recall
    f2 = np.divide(
        5 * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = max(
        range(len(thresholds)),
        key=lambda i: (float(f2[i]), float(precision[i]), float(thresholds[i])),
    )
    return float(thresholds[best])


def metrics_at(y_true, scores, threshold):
    result = evaluate(y_true, scores, threshold)
    p, r = result["precision"], result["recall"]
    result["f2"] = 5 * p * r / (4 * p + r) if (4 * p + r) else 0.0
    return result


def hash_directory(path):
    """Content fingerprint for the exact locally logged MLflow artifact tree."""
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if file.is_file():
            relative = file.relative_to(path).as_posix().encode("utf-8")
            payload = file.read_bytes()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(len(payload).to_bytes(8, "big"))
            digest.update(payload)
    return digest.hexdigest()


def locate_model(uri):
    if not uri.startswith("models:/m-"):
        raise ValueError("Expected the logged MLflow model URI from Phase 3.")
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    if not (local / "MLmodel").is_file():
        raise ValueError("MLflow model artifact is incomplete.")
    return local, hash_directory(local)


def positive_scores(model, X):
    probability = np.asarray(model.predict_proba(X))
    scores = probability[:, list(model.classes_).index(1)]
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Invalid classifier scores.")
    return scores


def setup_tracking(tracking_dir):
    configure_tracking(tracking_dir)
    mlflow.set_registry_uri(mlflow.get_tracking_uri())


def verify_decision(path, metadata):
    decision = read_json(path)
    payload = {k: v for k, v in decision.items() if k != "decision_sha256"}
    if decision["decision_sha256"] != canonical_sha256(payload):
        raise ValueError("Frozen decision checksum mismatch.")
    if decision["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Frozen decision is for a different dataset.")
    return decision


def prepare(data, manifest, metadata, experiment_dir, release_dir, tracking_dir):
    """Use validation ONLY to select and freeze an operating point."""
    setup_tracking(tracking_dir)
    selected = read_json(experiment_dir / "latest_selection.json")
    if selected["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Latest experiment uses a different dataset.")
    scope = release_dir / metadata["dataset_sha256"]
    decision_path = scope / "decision.json"
    if decision_path.exists():
        existing = verify_decision(decision_path, metadata)
        if existing["benchmark_id"] != selected["benchmark_id"]:
            raise ValueError("A release decision is already frozen for this dataset.")
        print("Using existing frozen decision; threshold not reoptimized.")
        return existing
    if (scope / "test_started.json").exists():
        raise ValueError("Holdout has already been accessed for this dataset.")

    client = MlflowClient()
    run = client.get_run(selected["candidate_run_id"])
    expected_tags = {
        "dataset_sha256": metadata["dataset_sha256"],
        "benchmark_id": selected["benchmark_id"],
        "model_name": selected["candidate"],
        "benchmark_candidate": "true",
    }
    if any(run.data.tags.get(k) != v for k, v in expected_tags.items()):
        raise ValueError("Candidate run lineage or status mismatch.")
    if run.info.status != "FINISHED":
        raise ValueError("Candidate run is not finished.")
    logged = client.get_logged_model(selected["candidate_model_uri"].split("/")[-1])
    if logged.source_run_id != selected["candidate_run_id"]:
        raise ValueError("MLflow model does not belong to the selected run.")
    local, model_hash = locate_model(selected["candidate_model_uri"])
    model = mlflow.sklearn.load_model(str(local))

    val_ids = manifest.loc[manifest.split == "validation", "row_id"].to_numpy()
    X_val = data.iloc[val_ids][FEATURES]
    y_val = data.iloc[val_ids][TARGET].to_numpy()
    scores = positive_scores(model, X_val)

    saved = pd.read_csv(experiment_dir / selected["benchmark_id"] / "validation_predictions.csv")
    if not np.array_equal(saved["row_id"].to_numpy(), val_ids):
        raise ValueError("Validation row IDs differ from the frozen split.")
    if not np.array_equal(saved[TARGET].to_numpy(), y_val):
        raise ValueError("Validation label mismatch.")
    if not np.allclose(saved[selected["candidate"] + "_probability"], scores, rtol=1e-6, atol=1e-8):
        raise ValueError("Loaded model scores differ from benchmark predictions.")

    threshold = choose_threshold(y_val, scores)
    decision = {
        "dataset_sha256": metadata["dataset_sha256"],
        "benchmark_id": selected["benchmark_id"],
        "candidate": selected["candidate"],
        "candidate_run_id": selected["candidate_run_id"],
        "model_uri": selected["candidate_model_uri"],
        "model_sha256": model_hash,
        "selection_policy": "maximize validation F2; tie-break precision then threshold",
        "threshold": threshold,
        "validation_at_0_5": metrics_at(y_val, scores, 0.5),
        "validation_at_selected": metrics_at(y_val, scores, threshold),
        "scope": "synthetic portfolio benchmark; not production approved",
        "scores_are_calibrated": False,
    }
    decision["decision_sha256"] = canonical_sha256(decision)
    write_json(decision_path, decision, exclusive=True)
    return decision


def evaluate_holdout(data, manifest, metadata, release_dir, tracking_dir):
    """Evaluate the frozen candidate on the held-out rows exactly once locally."""
    setup_tracking(tracking_dir)
    scope = release_dir / metadata["dataset_sha256"]
    decision = verify_decision(scope / "decision.json", metadata)
    result_path = scope / "test_result.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["decision_sha256"] != decision["decision_sha256"]:
            raise ValueError("Test result decision mismatch.")
        print("Returning existing holdout result; not scoring the test data again.")
        return result
    if (scope / "test_started.json").exists():
        raise ValueError("A previous holdout attempt was interrupted. Inspect the release record; do not retune.")

    local, model_hash = locate_model(decision["model_uri"])
    if model_hash != decision["model_sha256"]:
        raise ValueError("Model artifact has changed since the decision was frozen.")
    model = mlflow.sklearn.load_model(str(local))
    # Persistent one-shot marker before any test scoring. This is a local
    # workflow safeguard, not a tamper-proof security control.
    write_json(scope / "test_started.json", {
        "decision_sha256": decision["decision_sha256"]
    }, exclusive=True)
    test_ids = manifest.loc[manifest.split == "test", "row_id"].to_numpy()
    test = data.iloc[test_ids]
    scores = positive_scores(model, test[FEATURES])
    result = {
        "decision_sha256": decision["decision_sha256"],
        "model_sha256": decision["model_sha256"],
        "dataset_sha256": metadata["dataset_sha256"],
        "candidate": decision["candidate"],
        "test_rows": len(test),
        "test_metrics": metrics_at(test[TARGET], scores, decision["threshold"]),
        "scope": "fixed-threshold synthetic holdout; no deployment approval",
    }
    result["result_sha256"] = canonical_sha256(result)
    write_json(result_path, result, exclusive=True)
    # Preserve the result even if a later MLflow tracking write fails.
    with mlflow.start_run(run_name=f"holdout-{decision['benchmark_id']}"):
        mlflow.set_tags({
            "parent_candidate_run_id": decision["candidate_run_id"],
            "benchmark_id": decision["benchmark_id"],
            "dataset_sha256": metadata["dataset_sha256"],
            "evaluation_partition": "test",
            "deployment_approved": "false",
        })
        mlflow.log_metrics({f"test_{key}": float(value) for key, value in result["test_metrics"].items()})
        mlflow.log_artifact(str(scope / "decision.json"), artifact_path="release")
        mlflow.log_artifact(str(result_path), artifact_path="release")
    return result


def register_candidate(metadata, release_dir, tracking_dir):
    """Register only an evaluated candidate, with lineage and threshold tags."""
    setup_tracking(tracking_dir)
    scope = release_dir / metadata["dataset_sha256"]
    decision = verify_decision(scope / "decision.json", metadata)
    result = read_json(scope / "test_result.json")
    fields = {key: val for key, val in result.items() if key != "result_sha256"}
    if result["result_sha256"] != canonical_sha256(fields):
        raise ValueError("Holdout result checksum mismatch.")
    if result["decision_sha256"] != decision["decision_sha256"]:
        raise ValueError("Holdout result is for a different release decision.")
    _, model_hash = locate_model(decision["model_uri"])
    if model_hash != decision["model_sha256"] or model_hash != result["model_sha256"]:
        raise ValueError("Model artifact no longer matches evaluated candidate.")

    client = MlflowClient()
    record_path = scope / "registry.json"
    if record_path.exists():
        record = read_json(record_path)
        if record["decision_sha256"] != decision["decision_sha256"]:
            raise ValueError("Registry record does not match the frozen decision.")
        print("Already registered; no new model version created.")
        return record

    tags = {
        "release_decision_sha256": decision["decision_sha256"],
        "dataset_sha256": metadata["dataset_sha256"],
        "operating_threshold": str(decision["threshold"]),
        "test_average_precision": str(result["test_metrics"]["average_precision"]),
        "test_recall": str(result["test_metrics"]["recall"]),
        "test_f2": str(result["test_metrics"]["f2"]),
        "deployment_approved": "false",
        "scope": "synthetic portfolio benchmark",
        "candidate_run_id": decision["candidate_run_id"],
    }
    # Recover registration after interruption if a version with this unique
    # release checksum already exists.
    existing = [
        v for v in client.search_model_versions(f"name = '{REGISTRY_NAME}'")
        if v.tags.get("release_decision_sha256") == decision["decision_sha256"]
    ]
    if len(existing) > 1:
        raise ValueError("Multiple versions found for the same release; inspect registry.")
    model_version = existing[0] if existing else mlflow.register_model(
        model_uri=decision["model_uri"], name=REGISTRY_NAME, tags=tags,
    )
    client.set_registered_model_alias(REGISTRY_NAME, "candidate", model_version.version)
    record = {
        "name": REGISTRY_NAME,
        "version": str(model_version.version),
        "alias": "candidate",
        "version_uri": f"models:/{REGISTRY_NAME}/{model_version.version}",
        "decision_sha256": decision["decision_sha256"],
        "model_sha256": decision["model_sha256"],
        "deployment_approved": False,
    }
    write_json(record_path, record, exclusive=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "evaluate", "register"])
    args = parser.parse_args()
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    if args.step == "prepare":
        result = prepare(data, manifest, metadata, EXPERIMENT_DIR, RELEASE_DIR, TRACKING_DIR)
        print("\nFROZEN THRESHOLD DECISION")
    elif args.step == "evaluate":
        result = evaluate_holdout(data, manifest, metadata, RELEASE_DIR, TRACKING_DIR)
        print("\nFINAL HOLDOUT EVALUATION")
    else:
        result = register_candidate(metadata, RELEASE_DIR, TRACKING_DIR)
        print("\nREGISTERED MODEL CANDIDATE")
    print(json.dumps(result, indent=2))
    print(f"\nRelease records: {RELEASE_DIR / metadata['dataset_sha256']}")


if __name__ == "__main__":
    main()

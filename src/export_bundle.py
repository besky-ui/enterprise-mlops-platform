"""Export a portable serving bundle from the frozen, registered candidate."""
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow.sklearn
import numpy as np
from mlflow.tracking import MlflowClient

from src.bundle import (
    PIPELINE_FILE, REQUIREMENTS_FILE, file_sha256,
    load_bundle, record_sha256, verify_bundle,
)
from src.experiments import TRACKING_DIR
from src.ingest import FEATURES, MODEL_PATH
from src.release import (
    RELEASE_DIR, locate_model, positive_scores, read_json,
    setup_tracking, verify_decision, canonical_sha256,
)
from src.split import SPLIT_DIR, load_or_create_split

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "artifacts" / "serving_bundle"
PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn",
    "xgboost", "joblib", "threadpoolctl", "cloudpickle",
)


def export(data, split_manifest, metadata, release_dir, tracking_dir, destination):
    """Load one verified model version; no training or holdout scoring."""
    scope = release_dir / metadata["dataset_sha256"]
    decision = verify_decision(scope / "decision.json", metadata)
    result = read_json(scope / "test_result.json")
    if result["result_sha256"] != canonical_sha256({
        k: v for k, v in result.items() if k != "result_sha256"
    }):
        raise ValueError("Holdout result checksum mismatch.")
    registry = read_json(scope / "registry.json")
    if result["decision_sha256"] != decision["decision_sha256"] or (
        registry["decision_sha256"] != decision["decision_sha256"]
    ):
        raise ValueError("Release, evaluation and registry records do not match.")
    if (
        result["model_sha256"] != decision["model_sha256"]
        or registry["model_sha256"] != decision["model_sha256"]
    ):
        raise ValueError("Model artifact checksums in release records do not match.")
    if registry["deployment_approved"] is not False:
        raise ValueError("Expected a non-approved demonstration candidate.")

    setup_tracking(tracking_dir)
    client = MlflowClient()
    registered = client.get_model_version(registry["name"], registry["version"])
    if registered.tags.get("release_decision_sha256") != decision["decision_sha256"]:
        raise ValueError("Registry version is not the frozen release.")
    if registered.tags.get("deployment_approved") != "false":
        raise ValueError("Unexpected registry approval status.")
    if float(registered.tags["operating_threshold"]) != decision["threshold"]:
        raise ValueError("Registry threshold does not match the frozen release.")

    logged_id = decision["model_uri"].split("/")[-1]
    logged = client.get_logged_model(logged_id)
    if logged.source_run_id != decision["candidate_run_id"]:
        raise ValueError("Logged model does not belong to the frozen candidate run.")
    # MLflow 3 may leave ModelVersion.model_id unset but store the exact
    # models:/m-... URI in source (or the artifact location).
    registry_id = registered.model_id
    valid_sources = {decision["model_uri"], logged.artifact_location}
    if (registry_id is not None and registry_id != logged_id) or (
        registry_id != logged_id and registered.source not in valid_sources
    ):
        raise ValueError("Registry version does not reference the frozen MLflow model.")
    if registered.run_id and registered.run_id != decision["candidate_run_id"]:
        raise ValueError("Registry version run lineage mismatch.")
    local, source_hash = locate_model(decision["model_uri"])
    if source_hash != decision["model_sha256"]:
        raise ValueError("Frozen source model artifact has changed.")

    if destination.exists():
        existing = verify_bundle(destination)
        if existing["decision_sha256"] != decision["decision_sha256"]:
            raise ValueError("A different bundle exists. Preserve it before exporting a new version.")
        if existing["registry_version_uri"] != registry["version_uri"]:
            raise ValueError("Bundle registry version mismatch.")
        print("Existing serving bundle verified; no overwrite performed.")
        return existing

    pipeline = mlflow.sklearn.load_model(str(local))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, ignore_cleanup_errors=True) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        joblib.dump(pipeline, staged / PIPELINE_FILE)
        package_versions = {name: version(name) for name in PACKAGES}
        (staged / REQUIREMENTS_FILE).write_text(
            "".join(f"{name}=={ver}\n" for name, ver in package_versions.items()),
            encoding="utf-8",
        )
        bundle = {
            "bundle_format_version": 1,
            "candidate": decision["candidate"],
            "registry_model_name": registry["name"],
            "registry_model_version": registry["version"],
            "registry_version_uri": registry["version_uri"],
            "candidate_run_id": decision["candidate_run_id"],
            "dataset_sha256": metadata["dataset_sha256"],
            "decision_sha256": decision["decision_sha256"],
            "result_sha256": result["result_sha256"],
            "source_model_sha256": source_hash,
            "pipeline_sha256": file_sha256(staged / PIPELINE_FILE),
            "requirements_sha256": file_sha256(staged / REQUIREMENTS_FILE),
            "features": FEATURES,
            "threshold": decision["threshold"],
            "scores_are_calibrated": False,
            "deployment_approved": False,
            "purpose": "synthetic portfolio demo",
            "test_metrics": result["test_metrics"],
            "package_versions": package_versions,
        }
        bundle["manifest_sha256"] = record_sha256(bundle)
        (staged / "manifest.json").write_text(
            json.dumps(bundle, indent=2) + "\n", encoding="utf-8"
        )

        # Round-trip consistency check using a few validation rows only.
        example_ids = split_manifest.loc[
            split_manifest.split == "validation", "row_id"
        ].head(5).to_numpy()
        example = data.iloc[example_ids][FEATURES]
        restored, _ = load_bundle(staged)
        if not np.allclose(positive_scores(pipeline, example), positive_scores(restored, example)):
            raise ValueError("Portable bundle prediction mismatch.")
        staged.rename(destination)
    return verify_bundle(destination)


def main():
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    bundle = export(data, manifest, metadata, RELEASE_DIR, TRACKING_DIR, BUNDLE_DIR)
    print("\nSERVING BUNDLE")
    print(json.dumps(bundle, indent=2))
    print(f"\nBundle location: {BUNDLE_DIR}")
    print("Model and frozen threshold preserved. No retraining or holdout rescoring.")


if __name__ == "__main__":
    main()

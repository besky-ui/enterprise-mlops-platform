"""Construct a synthetic-only Docker build context without touching the real bundle."""
import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.bundle import PIPELINE_FILE, REQUIREMENTS_FILE, file_sha256, record_sha256, verify_bundle
from src.docker_smoke import SAMPLE

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "threadpoolctl", "cloudpickle")


def make_fixture_context(destination, source_root=ROOT, classifier=None, packages=PACKAGES):
    # Refuse to overwrite any existing path, including the real serving bundle.
    destination = Path(destination).resolve()
    source_root = Path(source_root).resolve()
    if destination == source_root or source_root in destination.parents:
        raise ValueError("CI context must be outside the project tree.")
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("Dockerfile", ".dockerignore", "requirements-api.txt"):
        shutil.copyfile(source_root / name, destination / name)
    (destination / "src").mkdir()
    for name in ("__init__.py", "api.py", "bundle.py", "docker_smoke.py"):
        shutil.copyfile(source_root / "src" / name, destination / "src" / name)

    if classifier is None:
        from xgboost import XGBClassifier
        classifier = XGBClassifier(n_estimators=12, max_depth=2, random_state=42, n_jobs=2)
    # Entirely generated data with synthetic labels, no UCI file or holdout.
    data = pd.DataFrame([{**SAMPLE, "type": ("L", "M", "H")[i % 3],
                          "torque_nm": float(22 + i), "tool_wear_min": i * 3}
                         for i in range(64)])
    labels = [int(i >= 38) for i in range(64)]
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["type"]),
        ("numeric", StandardScaler(), list(SAMPLE)[1:]),
    ])
    pipeline = Pipeline([("preprocess", preprocessor), ("classifier", classifier)])
    pipeline.fit(data, labels)
    bundle = destination / "artifacts" / "serving_bundle"
    bundle.mkdir(parents=True)
    joblib.dump(pipeline, bundle / PIPELINE_FILE)
    versions = {name: version(name) for name in packages}
    (bundle / REQUIREMENTS_FILE).write_text("".join(f"{k}=={v}\n" for k, v in versions.items()), encoding="utf-8")
    manifest = {
        "bundle_format_version": 1,
        "candidate": "ci_fixture_" + type(classifier).__name__.lower(),
        "registry_model_name": "ci-fixture-not-a-registered-model",
        "registry_model_version": "ci-fixture",
        "dataset_sha256": record_sha256({"source": "generated", "rows": data.to_dict(orient="records"), "labels": labels}),
        "decision_sha256": record_sha256({"purpose": "ci-fixture", "seed": 42, "threshold": 0.5}),
        "features": list(SAMPLE),
        "threshold": 0.5,
        "scores_are_calibrated": False,
        "deployment_approved": False,
        "purpose": "Synthetic CI fixture only; not the AI4I candidate and not registered or approved.",
        "package_versions": versions,
        "pipeline_sha256": file_sha256(bundle / PIPELINE_FILE),
        "requirements_sha256": file_sha256(bundle / REQUIREMENTS_FILE),
    }
    manifest["manifest_sha256"] = record_sha256(manifest)
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_bundle(bundle)
    score = float(pipeline.predict_proba(pd.DataFrame([SAMPLE]))[0, list(pipeline.classes_).index(1)])
    (destination / "expected-score.txt").write_text(str(score), encoding="utf-8")
    print("Created isolated CI fixture build context. No real model or data copied.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, type=Path)
    args = parser.parse_args()
    make_fixture_context(args.context)


if __name__ == "__main__":
    main()

"""Portable, MLflow-independent loading for a trusted local serving bundle."""
import hashlib
import json
from pathlib import Path

import joblib

PIPELINE_FILE = "pipeline.joblib"
REQUIREMENTS_FILE = "requirements-serving.txt"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_sha256(record: dict) -> str:
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_bundle(bundle_dir: Path) -> dict:
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    payload = {key: val for key, val in manifest.items() if key != "manifest_sha256"}
    if manifest["manifest_sha256"] != record_sha256(payload):
        raise ValueError("Bundle manifest checksum mismatch.")
    if manifest["bundle_format_version"] != 1:
        raise ValueError("Unsupported bundle version.")
    if not 0 <= manifest["threshold"] <= 1:
        raise ValueError("Invalid threshold in bundle.")
    if file_sha256(bundle_dir / PIPELINE_FILE) != manifest["pipeline_sha256"]:
        raise ValueError("Bundle pipeline checksum mismatch.")
    if file_sha256(bundle_dir / REQUIREMENTS_FILE) != manifest["requirements_sha256"]:
        raise ValueError("Bundle requirements checksum mismatch.")
    return manifest


def load_bundle(bundle_dir: Path):
    """Check integrity, then load a bundle created by this trusted project.

    Hashes detect changes, not authenticity. Never use arbitrary third-party
    joblib files or allow untrusted callers to supply the bundle location.
    """
    bundle_dir = Path(bundle_dir)
    manifest = verify_bundle(bundle_dir)
    pipeline = joblib.load(bundle_dir / PIPELINE_FILE)
    return pipeline, manifest

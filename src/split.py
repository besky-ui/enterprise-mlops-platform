"""Create a deterministic train/validation/test split manifest."""
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ingest import FEATURES, MODEL_PATH, TARGET

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
SEED = 42


def build_manifest(data: pd.DataFrame) -> pd.DataFrame:
    """Stratified 60/20/20 partitions; preserve positional row identity."""
    if list(data.columns) != FEATURES + [TARGET]:
        raise ValueError("Unexpected dataset schema.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Both binary target classes are required.")
    row_ids = list(range(len(data)))
    dev_ids, test_ids = train_test_split(
        row_ids, test_size=0.2, random_state=SEED, stratify=data[TARGET]
    )
    train_ids, val_ids = train_test_split(
        dev_ids, test_size=0.25, random_state=SEED,
        stratify=data.iloc[dev_ids][TARGET],
    )
    parts = [
        pd.DataFrame({"row_id": ids, "split": name})
        for name, ids in [
            ("train", train_ids), ("validation", val_ids), ("test", test_ids)
        ]
    ]
    return pd.concat(parts, ignore_index=True).sort_values("row_id").reset_index(drop=True)


def load_snapshot(model_path: Path):
    payload = model_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    data = pd.read_csv(io.BytesIO(payload))
    return data, digest


def load_or_create_split(model_path: Path, split_dir: Path):
    data, digest = load_snapshot(model_path)
    expected_manifest = build_manifest(data)
    manifest_path = split_dir / "manifest.csv"
    metadata_path = split_dir / "metadata.json"
    if manifest_path.exists() or metadata_path.exists():
        if not (manifest_path.exists() and metadata_path.exists()):
            raise ValueError("Incomplete split artifacts. Inspect data/splits before continuing.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("dataset_sha256") != digest or metadata.get("seed") != SEED:
            raise ValueError("Dataset or split configuration changed. Create a new versioned experiment.")
        manifest = pd.read_csv(manifest_path)
        if not manifest.equals(expected_manifest):
            raise ValueError("Saved manifest is inconsistent with the split configuration.")
    else:
        split_dir.mkdir(parents=True, exist_ok=True)
        manifest = expected_manifest
        manifest.to_csv(manifest_path, index=False)
        metadata = {
            "dataset_sha256": digest,
            "seed": SEED,
            "method": "stratified_random",
            "ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
            "note": "Row-wise random benchmark; not prospective or time-separated validation.",
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return data, manifest, metadata


def main():
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    counts = (
        data.assign(split=manifest["split"])
        .groupby("split")[TARGET]
        .agg(["size", "sum"])
        .rename(columns={"size": "rows", "sum": "failures"})
    )
    # Test membership is logged for partition QA, not model selection.
    print("DATASET SPLIT")
    print(counts.to_string())
    print(f"\nSeed: {metadata['seed']}")
    print(f"Dataset SHA-256: {metadata['dataset_sha256']}")
    print(f"Manifest: {SPLIT_DIR / 'manifest.csv'}")
    print("The test partition is reserved; do not use it for model selection.")


if __name__ == "__main__":
    main()

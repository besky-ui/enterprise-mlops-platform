"""Training worker, invoked only by the original ML virtual environment."""
import argparse
from pathlib import Path

import pandas as pd

from src.ingest import FEATURES, TARGET, MODEL_PATH
from src.split import SPLIT_DIR, load_or_create_split
from src.train import train_all
from src.orchestration_core import ROOT, run_directory, sha256, read_json, write_json, require


def prepare(run_id, model_path=MODEL_PATH, split_dir=SPLIT_DIR, artifact_root=ROOT / "artifacts"):
    # Never create or modify the frozen split, even if source files are missing.
    require((split_dir / "manifest.csv").is_file() and (split_dir / "metadata.json").is_file(),
            "Existing DVC-tracked split files are required. Restore them before running.")
    data, manifest, metadata = load_or_create_split(model_path, split_dir)
    mask = manifest["split"].isin(["train", "validation"])
    original_ids = manifest.loc[mask, "row_id"].to_numpy()
    development = data.iloc[original_ids].reset_index(drop=True)
    partitions = manifest.loc[mask, "split"].reset_index(drop=True)
    require(not development.isna().any().any(), "Missing development data.")
    require(set(partitions) == {"train", "validation"}, "Invalid development partitions.")
    directory = run_directory(artifact_root, "training", run_id)
    directory.mkdir(parents=True, exist_ok=False)
    data_path = directory / "development.csv"
    manifest_path = directory / "development_manifest.csv"
    development.to_csv(data_path, index=False)
    pd.DataFrame({"row_id": range(len(partitions)), "split": partitions,
                  "source_row_id": original_ids}).to_csv(manifest_path, index=False)
    record = {"dataset_sha256": metadata["dataset_sha256"],
              "development_sha256": sha256(data_path), "development_manifest_sha256": sha256(manifest_path),
              "train_rows": int((partitions == "train").sum()),
              "validation_rows": int((partitions == "validation").sum()), "test_rows_used_for_training": 0}
    write_json(directory / "preparation.json", record)
    print(f"Prepared train={record['train_rows']}, validation={record['validation_rows']}; no test rows exported.")


def train(run_id, artifact_root=ROOT / "artifacts", report_root=ROOT / "reports"):
    directory = run_directory(artifact_root, "training", run_id)
    reports = run_directory(report_root, "training", run_id)
    record = read_json(directory / "preparation.json")
    data_path = directory / "development.csv"
    manifest_path = directory / "development_manifest.csv"
    require(sha256(data_path) == record["development_sha256"]
            and sha256(manifest_path) == record["development_manifest_sha256"], "Development snapshot changed.")
    data, manifest = pd.read_csv(data_path), pd.read_csv(manifest_path)
    require(list(data.columns) == FEATURES + [TARGET], "Unexpected development schema.")
    require(set(manifest["split"]) == {"train", "validation"}
            and manifest["row_id"].tolist() == list(range(len(data)))
            and manifest["source_row_id"].is_unique, "Invalid development manifest.")
    require(int((manifest["split"] == "train").sum()) == record["train_rows"]
            and int((manifest["split"] == "validation").sum()) == record["validation_rows"],
            "Development counts differ from preparation record.")
    reports.mkdir(parents=True, exist_ok=False)
    _, report = train_all(data, manifest, directory / "models", reports, record)
    require(report["test_evaluated"] is False, "Unexpected test evaluation.")
    print("Development training and validation complete. No MLflow registry modification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train"])
    parser.add_argument("run_id")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.run_id)
    else:
        train(args.run_id)


if __name__ == "__main__":
    main()

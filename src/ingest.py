"""Download the AI4I dataset and build a validated, leakage-safe dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "ai4i.csv"
MODEL_PATH = ROOT / "data" / "processed" / "ai4i_modeling.csv"

FEATURE_MAP = {
    "Type": "type",
    "Air temperature": "air_temperature_k",
    "Process temperature": "process_temperature_k",
    "Rotational speed": "rotational_speed_rpm",
    "Torque": "torque_nm",
    "Tool wear": "tool_wear_min",
}
TARGET = "machine_failure"
FEATURES = list(FEATURE_MAP.values())


def prepare_data(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Select only inference-time features and a single binary target."""
    if features.empty or len(features) != len(targets):
        raise ValueError("Features and targets must be nonempty and have equal lengths.")
    if not features.index.equals(targets.index):
        raise ValueError("Feature and target row indices do not match.")

    # Explicit allowlist: IDs and all five failure-type labels are excluded.
    data = features.loc[:, list(FEATURE_MAP)].rename(columns=FEATURE_MAP).copy()
    data[TARGET] = targets.loc[:, "Machine failure"]

    if data.isna().any().any():
        raise ValueError("Missing values detected.")
    if not data["type"].isin(["L", "M", "H"]).all():
        raise ValueError("Unexpected product type.")
    for name in FEATURES[1:] + [TARGET]:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Non-finite values detected in {name}.")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("The target must contain only 0 or 1.")
    if data[TARGET].nunique() != 2:
        raise ValueError("Both target classes must be present.")
    data[TARGET] = data[TARGET].astype(int)
    return data


def save_snapshot(features: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Store the source snapshot and a separate modeling table."""
    modeling = prepare_data(features, targets)
    raw = pd.concat([features, targets], axis=1)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_PATH, index=False)
    modeling.to_csv(MODEL_PATH, index=False)
    return modeling


def main() -> None:
    # Import lazily so validation and tests do not require network access.
    from ucimlrepo import fetch_ucirepo

    print("Fetching AI4I dataset from UCI (dataset ID 601)...")
    dataset = fetch_ucirepo(id=601)
    data = save_snapshot(dataset.data.features, dataset.data.targets)
    print(f"Raw source snapshot: {RAW_PATH}")
    print(f"Modeling dataset:    {MODEL_PATH}")
    print(f"Rows: {len(data):,} | Features: {len(FEATURES)}")
    print(f"Target: {TARGET}")
    print("Validation passed.")
    print(data.head().to_string(index=False))


if __name__ == "__main__":
    main()

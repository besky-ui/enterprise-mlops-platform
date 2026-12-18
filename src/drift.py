"""Feature-only drift comparison against the immutable train partition."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.ingest import FEATURES, MODEL_PATH
from src.split import SPLIT_DIR, load_or_create_split
from src.orchestration_core import ROOT, write_json
from src.bundle import verify_bundle

CATEGORIES = ("L", "M", "H")
MIN_WINDOW = 100
MODERATE = 0.10
HIGH = 0.25
REPORT_DIR = ROOT / "reports" / "monitoring"


def validate_features(frame):
    if list(frame.columns) != FEATURES:
        raise ValueError("Window must contain exactly the six sensor features in schema order, no target or IDs.")
    if len(frame) < MIN_WINDOW:
        raise ValueError(f"At least {MIN_WINDOW} rows required for this demo drift window.")
    if frame.isna().any().any() or not frame["type"].isin(CATEGORIES).all():
        raise ValueError("Invalid or missing sensor values/product type.")
    result = frame.copy()
    for name in FEATURES[1:]:
        result[name] = pd.to_numeric(result[name], errors="raise")
        if not np.isfinite(result[name]).all():
            raise ValueError(f"Non-finite values in {name}.")
    for name in ("air_temperature_k", "process_temperature_k"):
        if not ((result[name] > 0) & (result[name] <= 1000)).all():
            raise ValueError(f"Out-of-range {name}.")
    for name, maximum in (("rotational_speed_rpm", 1000000), ("torque_nm", 1000000), ("tool_wear_min", 10000000)):
        if not ((result[name] >= 0) & (result[name] <= maximum)).all():
            raise ValueError(f"Out-of-range {name}.")
        if name != "torque_nm" and not (result[name] % 1 == 0).all():
            raise ValueError(f"Non-integer values in {name}.")
    return result


def psi(expected_counts, observed_counts):
    """PSI with a 0.5 pseudocount in every bucket to handle empty bins."""
    expected = np.asarray(expected_counts, dtype=float) + 0.5
    observed = np.asarray(observed_counts, dtype=float) + 0.5
    expected /= expected.sum()
    observed /= observed.sum()
    return float(max(0.0, np.sum((observed - expected) * np.log(observed / expected))))


def compare(reference, current):
    ref, cur = validate_features(reference), validate_features(current)
    results = []
    for feature in FEATURES:
        if feature == "type":
            e = [int((ref[feature] == c).sum()) for c in CATEGORIES]
            o = [int((cur[feature] == c).sum()) for c in CATEGORIES]
            bins = list(CATEGORIES)
        else:
            values = ref[feature].to_numpy(dtype=float)
            if values.min() == values.max():
                # Preserve a bucket for the constant value and both tails.
                edges = np.array([values[0], np.nextafter(values[0], np.inf)])
            else:
                edges = np.unique(np.quantile(values, np.arange(0.1, 1.0, 0.1)))
            boundaries = np.r_[-np.inf, edges, np.inf]
            e = np.histogram(values, bins=boundaries)[0].tolist()
            o = np.histogram(cur[feature].to_numpy(dtype=float), bins=boundaries)[0].tolist()
            bins = ["-inf", *edges.tolist(), "+inf"]
        score = psi(e, o)
        status = "high" if score >= HIGH else "moderate" if score >= MODERATE else "stable"
        results.append({"feature": feature, "psi": score, "status": status,
                        "bins": bins, "reference_counts": e, "window_counts": o})
    return results


def load_reference():
    if not (SPLIT_DIR / "manifest.csv").is_file() or not (SPLIT_DIR / "metadata.json").is_file():
        raise FileNotFoundError("Restore the existing DVC split first; no new split is created.")
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    bundle = verify_bundle(ROOT / "artifacts" / "serving_bundle")
    if bundle["dataset_sha256"] != metadata["dataset_sha256"]:
        raise ValueError("Reference dataset does not match the deployed serving bundle's training lineage.")
    train_ids = manifest.loc[manifest["split"] == "train", "row_id"].to_numpy()
    reference = data.iloc[train_ids][FEATURES].reset_index(drop=True)
    return validate_features(reference), metadata["dataset_sha256"], bundle["registry_model_version"]


def demo_window(reference, scenario, rows=500):
    if rows < MIN_WINDOW or rows > len(reference):
        raise ValueError("Demo window size must be between 100 and the training reference size.")
    window = reference.sample(n=rows, random_state=2026).reset_index(drop=True).copy()
    if scenario == "shifted":
        window["air_temperature_k"] += 6.0
        window["torque_nm"] += 12.0
        window["rotational_speed_rpm"] = (window["rotational_speed_rpm"] - 250).clip(lower=0)
        window.loc[window.index[::2], "type"] = "H"
    elif scenario != "baseline":
        raise ValueError("Unknown demo scenario.")
    return window


def build_report(reference, window, scenario, dataset_hash, model_version):
    if scenario not in {"baseline", "shifted", "external"}:
        raise ValueError("Unknown monitoring scenario.")
    features = compare(reference, window)
    return {
        "schema_version": 1, "run_id": uuid4().hex,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario, "dataset_sha256": dataset_hash,
        "model_version": str(model_version), "reference_partition": "train",
        "reference_rows": len(reference), "window_rows": len(window),
        "moderate_threshold": MODERATE, "high_threshold": HIGH,
        "features": features,
        "note": "Feature drift only; heuristic PSI thresholds, no labels, no measured performance, no retraining.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["baseline", "shifted", "external"])
    parser.add_argument("--csv", type=Path, help="Required only for external feature-only window.")
    parser.add_argument("--rows", type=int, default=500, help="Synthetic demo sample size.")
    args = parser.parse_args()
    if (args.scenario == "external") != bool(args.csv):
        parser.error("Provide --csv only for external scenario.")
    reference, digest, model_version = load_reference()
    window = pd.read_csv(args.csv) if args.scenario == "external" else demo_window(reference, args.scenario, args.rows)
    report = build_report(reference, window, args.scenario, digest, model_version)
    write_json(REPORT_DIR / f"drift-{report['run_id']}.json", report)
    write_json(REPORT_DIR / "latest.json", report)
    print(f"DRIFT REPORT: {args.scenario.upper()} | reference={len(reference)} | window={len(window)}")
    for feature in report["features"]:
        print(f"{feature['feature']:26} PSI={feature['psi']:.4f}  {feature['status']}")
    print(f"Saved: {REPORT_DIR / 'latest.json'}")
    print("No reserved test data scored, no production decision, no model updates.")


if __name__ == "__main__":
    main()

"""Train reproducible classifiers and compare them on validation data only."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.ingest import FEATURES, MODEL_PATH, TARGET
from src.split import SEED, SPLIT_DIR, load_or_create_split

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "artifacts" / "models"
REPORT_DIR = ROOT / "reports" / "training"


def build_models():
    """Each classifier receives its own fitted preprocessing pipeline."""
    classifiers = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=2,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, learning_rate=0.08,
            class_weight="balanced", random_state=SEED,
        ),
    }
    models = {}
    for name, classifier in classifiers.items():
        preprocessor = ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["type"]),
            ("numeric", StandardScaler(), FEATURES[1:]),
        ])
        models[name] = Pipeline([
            ("preprocess", preprocessor),
            ("classifier", classifier),
        ])
    return models


def evaluate(y_true, probabilities, threshold=0.5):
    """Compute classification and ranking metrics at a fixed threshold."""
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train_all(data, manifest, model_dir: Path, report_dir: Path, metadata: dict):
    """Train on train only, compare on validation only; never score test."""
    train_ids = manifest.loc[manifest["split"] == "train", "row_id"].to_numpy()
    val_ids = manifest.loc[manifest["split"] == "validation", "row_id"].to_numpy()
    X_train = data.iloc[train_ids][FEATURES]
    y_train = data.iloc[train_ids][TARGET]
    X_val = data.iloc[val_ids][FEATURES]
    y_val = data.iloc[val_ids][TARGET]
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    results = []
    predictions = pd.DataFrame({"row_id": val_ids, TARGET: y_val.to_numpy()})

    for name, model in build_models().items():
        print(f"Training {name}...")
        start = time.perf_counter()
        # Limit BLAS/OpenMP workers on laptops and CI.
        with threadpool_limits(limits=2):
            model.fit(X_train, y_train)
            duration = time.perf_counter() - start
            probability = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
        metrics = evaluate(y_val, probability)
        metrics["model"] = name
        metrics["fit_seconds"] = round(duration, 3)
        results.append(metrics)
        predictions[name + "_probability"] = probability
        joblib.dump(model, model_dir / f"{name}.joblib")

    table = pd.DataFrame(results).sort_values(
        ["average_precision", "model"], ascending=[False, True]
    ).reset_index(drop=True)
    table = table[["model"] + [c for c in table.columns if c != "model"]]
    table.to_csv(report_dir / "validation_metrics.csv", index=False)
    predictions.to_csv(report_dir / "validation_predictions.csv", index=False)
    ranked_trainable = table[table["model"] != "dummy"]
    candidate = ranked_trainable.iloc[0]
    report = {
        "selection_metric": "average_precision",
        "evaluation_partition": "validation",
        "candidate": str(candidate["model"]),
        "candidate_average_precision": float(candidate["average_precision"]),
        "dummy_average_precision": float(table.loc[table.model == "dummy", "average_precision"].iloc[0]),
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_evaluated": False,
        "threshold": 0.5,
        "dataset_sha256": metadata["dataset_sha256"],
        "random_seed": SEED,
        "model_note": "Weighted model probabilities may be uncalibrated; candidate is not a deployed model.",
    }
    (report_dir / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return table, report


def main():
    data, manifest, metadata = load_or_create_split(MODEL_PATH, SPLIT_DIR)
    metrics, report = train_all(data, manifest, MODEL_DIR, REPORT_DIR, metadata)
    columns = ["model", "accuracy", "precision", "recall", "f1", "average_precision", "roc_auc", "fp", "fn"]
    print("\nVALIDATION RESULTS (fixed threshold = 0.5)")
    print(metrics[columns].to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(f"\nCandidate by average precision: {report['candidate']}")
    print("The test split has not been scored.")
    print(f"Saved models: {MODEL_DIR}")
    print(f"Saved reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
